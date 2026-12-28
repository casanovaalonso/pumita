"""One public entry point for offline MoE preparation and optional local serving."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from .adapters import reader
from .adapters.arrays import example
from .calibration import calibrate, load_stats
from .core import QuantizationConfig
from .pipeline import quantize, verify_export
from .policies import plan_precision
from .provenance import source_receipt
from .quantizers import HipQuantizer
from .runtime import local
from .storage import digest, fingerprint, read


def level_table():
    here = Path(__file__).resolve()
    table = here.with_name("levels") / "levels.f32le"
    if not table.exists():
        table = here.parents[2] / "formats/trellis-h64-v1/levels.f32le"
    if digest(table) != "ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f":
        raise ValueError("Invalid circular H64 level table")
    return table


def parser():
    top = argparse.ArgumentParser(prog="pumita", description=__doc__, allow_abbrev=False)
    sub = top.add_subparsers(dest="action", required=True)

    def command(name, help_text):
        return sub.add_parser(name, help=help_text, description=help_text, allow_abbrev=False)

    command("example", "Create a small routed MoE with synthetic calibration data").add_argument(
        "destination", type=Path
    )
    command("inspect", "Read the input architecture without loading its weights").add_argument(
        "source", type=Path
    )
    collect = command("calibrate", "Validate captured teacher activations and record routing counts")
    collect.add_argument("--output", required=True, type=Path)
    plan = command("plan", "Estimate attainable routed bits and byte counts before encoding")
    plan.add_argument("calibration", type=Path)
    plan.add_argument("--details", action="store_true", help="Include every precision decision")
    encode = command("quantize", "Stream or resume HIP encoding of routed experts")
    encode.add_argument("--calibration", type=Path, required=True)
    encode.add_argument("--encoder-dir", type=Path, required=True)
    encode.add_argument("--output", type=Path, required=True)
    encode.add_argument("--batch-size", type=int, default=1, help="Experts per HIP batch (1-32)")
    encode.add_argument("--device", type=int, help="Physical HIP ordinal")
    for p in (collect, encode):
        p.add_argument("--publishable", action="store_true", help="Require verified publication provenance")
        p.add_argument("source", type=Path)
        p.add_argument("--dataset", type=Path, help="Captured activations and routes (defaults to source)")
        p.add_argument("--inventory", type=Path, help="Verified inventory for Qwen4 BF16")
    for p in (encode, plan):
        p.add_argument("--bpw", type=float, default=2.25)
        p.add_argument("--policy", choices=("uniform", "mixed-down", "mixed-expert", "explicit"))
        p.add_argument(
            "--explicit", type=Path, help="JSON mapping layer:expert to codecs in projection order"
        )
    export = command("export", "Write a Qwen4 Caldera file with compatible dense and tokenizer sections")
    export.add_argument("source", type=Path)
    export.add_argument("--format", choices=("caldera",), default="caldera")
    export.add_argument("--experimental", action="store_true", help="Export historical artifacts without publication provenance")
    for flag in ("caldera", "base", "output"):
        export.add_argument("--" + flag, type=Path, required=True)
    local.add_commands(command)
    return top


def _adapter(args):
    return reader(args.source).open_adapter(args.source, dataset=args.dataset, inventory=args.inventory)


def _config(args):
    policy = args.policy or (
        "explicit" if args.explicit else "uniform" if args.bpw == 2.25 else "mixed-expert"
    )
    if bool(args.explicit) != (policy == "explicit"):
        raise ValueError("Use --explicit decisions.json with the explicit policy only")
    return QuantizationConfig(policy, args.bpw, read(args.explicit) if args.explicit else None)


def _run_encoder(args, stats, config, plan):
    table = level_table()
    folder = args.encoder_dir.resolve(strict=True)
    libs = []
    if plan.q4_matrices:
        libs.append(folder / "qwen_mixed_probe.dll")
    if plan.q4_matrices < len(stats.spec.roles) * stats.spec.layers * stats.spec.experts:
        libs.append(folder / "trellis_tiled.dll")
    if (
        not (args.output / "run.json").exists()
        and shutil.disk_usage(args.output.resolve().anchor).free < plan.payload_bytes
    ):
        raise ValueError(f"Need at least {plan.payload_bytes} free bytes for matrix payloads")
    source = _adapter(args)
    if source.spec != stats.spec:
        raise ValueError("Input and calibration geometries disagree")
    if args.publishable:
        if stats.usage != "publishable":
            raise ValueError("Publishable quantization requires publishable calibration")
        source_receipt(stats.provenance, stats.identity)
        if source.identity != stats.identity:
            raise ValueError("Adapter provenance disagrees with calibration")
    sdk = local.hip_root()
    device = local.select_device(sdk, args.device)
    for key in ("ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        os.environ.pop(key, None)
    os.environ.update(local.engine_env(sdk, device))
    from .runtime.qwen_hip_sdk import check_encoder_imports, load_runtime

    runtime, version = load_runtime(sdk / "bin")
    for library in libs:
        module = check_encoder_imports(library)
        if library.name == "trellis_tiled.dll" and (
            getattr(module, "trellis_mode", lambda: 0)() != 2
            or getattr(module, "trellis_ablation", lambda: 0)() != 3
        ):
            raise ValueError("Expected the refined circular H64 encoder")
    identity = fingerprint(
        dict(
            dlls={lib.name: digest(lib) for lib in libs},
            hip=version,
            runtime=digest(Path(runtime._name)),
            table=digest(table),
            recipe=1,
        )
    )
    encoder_files = {lib.name: lib for lib in libs}
    encoder_files["hip-runtime"] = Path(runtime._name)
    if args.publishable:
        identity = fingerprint(dict(artifacts={name: digest(path) for name, path in encoder_files.items()},
                                    recipe="pumita-ldlq-v1"))
    with HipQuantizer(folder, table) as encoder:
        manifest = quantize(
            source, stats, config, encoder, args.output, encoder_identity=identity, batch_size=args.batch_size,
            publishable=args.publishable, encoder_files=encoder_files
        )
    return dict(
        manifest=str(args.output / "manifest.json"),
        fingerprint=manifest.fingerprint,
        expert_bytes=plan.expert_bytes,
        bpw=plan.bpw,
    )


def run(args):
    if args.action == "example":
        example(args.destination)
        return dict(source=str(args.destination))
    if args.action == "inspect":
        spec = reader(args.source).inspect_model(args.source)
        return asdict(spec)
    if args.action == "calibrate":
        stats = calibrate(_adapter(args), args.output, publishable=args.publishable)
        return dict(calibration=str(args.output), spec=asdict(stats.spec), identity=stats.identity)
    if args.action in ("plan", "quantize"):
        stats, config = load_stats(args.calibration), _config(args)
        plan = plan_precision(stats.spec, stats.counts, config)
        if args.action == "plan":
            data = plan.as_dict()
            data["usage"] = stats.usage
            data["provenance"] = stats.provenance
            if not args.details:
                data.pop("decisions")
            return data
        return _run_encoder(args, stats, config, plan)
    if args.action == "export":
        from .exporters.caldera import export

        manifest = verify_export(args.source) if args.experimental else read(args.source / "manifest.json")
        if not isinstance(manifest, dict) or not isinstance(manifest.get("spec"), dict):
            raise ValueError("Invalid MoE manifest or model specification")
        if "gate" not in manifest["spec"].get("roles", ["gate"]):
            raise ValueError("Caldera export requires Qwen4 gate/up/down experts")
        path = export(args.source, args.output, caldera=args.caldera, base=args.base, table=level_table(),
                      experimental=args.experimental)
        return dict(pack=str(path), usage="experimental" if args.experimental else "publishable")
    if args.action == "verify" and args.source:
        data = verify_export(args.source)
        return dict(verified=True, experts=len(data["experts"]))
    return local.run(args)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = run(args)
        if result is not None:
            print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        OverflowError,
        FloatingPointError,
        subprocess.SubprocessError,
    ) as exc:
        print(f"pumita {args.action}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
