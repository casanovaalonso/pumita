"""Read back all 40 physical H64 banks serially with the HIP 7.2.1 grouped reader."""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from qwen_bf16_shards import _unique
from qwen_bf16_verify_banks import digest, reference
from serve_qwen_h64 import SDK_DLLS, evaluation_environment, verify_digest

BANK_BYTES = 256 * 3 * 2048 * 512 // 64 * 18


def load(path):
    return json.loads(path.read_bytes(), object_pairs_hook=_unique)


def write(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")


def checked_output(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    header = "real_layer experts=256 inputs=unit prompt_bitwise_fp16=805306368"
    if ([line for line in lines if line.startswith("real_layer ")] != [header]
            or lines.count("PASS") != 1 or lines[-1:] != ["PASS"]
            or any(re.search(r"\b(?:FAIL|ERROR)\b", line) for line in lines)):
        raise ValueError("Missing successful 256-expert unit-vector FP16 readback")
    metrics = {}
    for label, count in (("SwiGLU", 131072), ("down", 524288)):
        rows = [line for line in lines if line.startswith(label + " ")]
        if len(rows) != 1:
            raise ValueError(f"Missing or duplicated {label} metrics")
        match = re.fullmatch(r"\S+ count=(\d+) max_abs=(\S+) max_rel=(\S+) relative_l2=(\S+)", rows[0])
        if match is None or int(match[1]) != count:
            raise ValueError(f"Invalid {label} count or metrics")
        values = [float(value) for value in match.groups()[1:]]
        if not all(math.isfinite(value) and value >= 0 for value in values):
            raise ValueError(f"Non-finite or negative {label} metrics")
        metrics[label] = dict(zip(("max_abs", "max_rel", "relative_l2"), values))
        metrics[label]["count"] = count
    return dict(experts=256, inputs="unit", prompt_bitwise_fp16=805306368, metrics=metrics)


def build_identity(build, reader):
    receipt_path = build/"h64-build.json"
    receipt = load(receipt_path)
    if not isinstance(receipt, dict):
        raise ValueError("Invalid H64 build receipt")
    expected = {}
    for name in (reader.name, *SDK_DLLS):
        values = [value for path, value in receipt.items() if Path(path).name == name]
        if len(values) != 1 or not isinstance(values[0], str) or not re.fullmatch("[0-9a-f]{64}", values[0]):
            raise ValueError(f"Missing or ambiguous build hash: {name}")
        expected[name] = values[0]
    if any(expected[name] != value for name, value in SDK_DLLS.items()):
        raise ValueError("Build receipt does not use the official HIP 7.2.1 SDK")
    verify_digest(reader, expected[reader.name])
    # Reject an older runtime import even if an old SDK happens to remain on PATH.
    imports = set(re.findall(rb"amdhip64_[0-9]+\.dll", reader.read_bytes().lower()))
    if imports != {b"amdhip64_7.dll"}:
        raise ValueError("Reader must import only HIP 7 runtime")
    return dict(receipt_sha256=digest(receipt_path), reader_sha256=expected[reader.name], sdk=SDK_DLLS)


def check_scripts(hashes):
    for path, expected in hashes.items():
        verify_digest(Path(path), expected)


def command(argv, env, cwd, log, record):
    record.update(argv=list(map(str, argv)), log=log.name)
    try:
        with log.open("xb") as stream:
            result = subprocess.run(record["argv"], cwd=cwd, env=env, stdout=stream,
                                    stderr=subprocess.STDOUT, timeout=600, check=False)
        record["exit"] = result.returncode
    finally:
        if log.is_file():
            record["log_sha256"] = digest(log)
    if result.returncode:
        raise RuntimeError(f"Command exit {result.returncode}; see {log}")


def clean_fixture(folder):
    # This newly created directory belongs exclusively to this invocation.
    # Preserve anything other than this fixture and the converter's own staging files.
    if folder.is_symlink() or getattr(folder, "is_junction", lambda: False)():
        raise ValueError(f"Refusing linked temporary directory: {folder}")
    for path in folder.iterdir():
        if (path.is_symlink() or not path.is_file()
                or (path.name != "fixture.basalt"
                    and not re.fullmatch(r"\.fixture\.basalt\.[0-9a-f]{32}\.partial", path.name))):
            raise ValueError(f"Unexpected temporary entry; preserving it: {path}")
        path.unlink()
    folder.rmdir()


def run(args):
    caldera, build, banks, out = (getattr(args, name).resolve() for name in ("caldera", "build", "banks", "out"))
    for source in (caldera, build, banks):
        if out == source or out in source.parents or source in out.parents:
            raise ValueError(f"Output overlaps input: {source}")
    out.mkdir(parents=True, exist_ok=False)
    report = dict(schema="qwen-h64-readback-v1", passed=False, caldera=str(caldera),
                  build=str(build), banks=str(banks), layers=[], python=sys.executable)
    try:
        manifest, manifest_hash = reference(banks)
        reader = build/"trellis_h64_grouped.exe"
        report.update(build_identity(build, reader), manifest_sha256=manifest_hash)
        env = evaluation_environment(reader)
        report.update(visible=env["HIP_VISIBLE_DEVICES"], hip_path=env["HIP_PATH"])
        convert = caldera/"tools/convert"
        script = convert/"trellis_h64_fixture.py"
        if not script.is_file():
            raise ValueError(f"Missing fixture converter: {script}")
        scripts = {str(path): digest(path) for path in sorted(convert.glob("*.py"))}
        scripts[str(Path(__file__).resolve())] = digest(Path(__file__).resolve())
        report["scripts"] = scripts
        for layer in range(40):
            rec = dict(layer=layer, passed=False, bank_sha256=manifest["layers"][str(layer)],
                       manifest_sha256=manifest_hash, reader_sha256=report["reader_sha256"],
                       fixture_script_sha256=scripts[str(script)])
            report["layers"].append(rec)
            temporary = None
            try:
                check_scripts(scripts)
                verify_digest(build/"h64-build.json", report["receipt_sha256"])
                verify_digest(reader, report["reader_sha256"])
                verify_digest(banks/"manifest.json", manifest_hash)
                bank = banks/f"layer-{layer:02}.bin"
                if bank.stat().st_size != BANK_BYTES:
                    raise ValueError(f"Incorrect bank size at layer {layer}")
                verify_digest(bank, rec["bank_sha256"])
                temporary = Path(tempfile.mkdtemp(prefix=f"fixture-{layer:02}-", dir=out))
                fixture = temporary/"fixture.basalt"
                rec["convert"] = {}
                command([sys.executable, "-EBs", script, "--source", banks, "--layer", str(layer), "--out", fixture],
                        env, convert, out/f"layer-{layer:02}-convert.log", rec["convert"])
                if not fixture.is_file() or not fixture.stat().st_size:
                    raise ValueError("Converter did not create a nonempty fixture")
                rec["fixture_sha256"] = digest(fixture)
                rec["readback"] = {}
                # Revalidate inputs and the official SDK before each GPU subprocess.
                check_scripts(scripts)
                verify_digest(reader, report["reader_sha256"])
                env = evaluation_environment(reader)
                command([reader, "--real-layer", fixture], env, build,
                        out/f"layer-{layer:02}-readback.log", rec["readback"])
                rec.update(checked_output((out/f"layer-{layer:02}-readback.log").read_text(errors="replace")))
                verify_digest(fixture, rec["fixture_sha256"])
                verify_digest(bank, rec["bank_sha256"])
                verify_digest(banks/"manifest.json", manifest_hash)
                verify_digest(reader, report["reader_sha256"])
                check_scripts(scripts)
                rec["passed"] = True
            except BaseException as exc:
                rec["error"] = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                try:
                    if temporary is not None:
                        clean_fixture(temporary)
                except BaseException as exc:
                    rec.update(passed=False, error=f"{type(exc).__name__}: {exc}")
                    raise
                finally:
                    write(out/f"layer-{layer:02}.json", rec)
                    write(out/"run.json", report)
            print(f"H64 readback layer {layer}: PASS", flush=True)
        report["passed"] = True
        return report
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        write(out/"run.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("caldera", "build", "banks", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
