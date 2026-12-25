"""Check both complete expert layouts against historical calibration counts, without HIP."""

import argparse
import json
import sys
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from pumita.adapters.qwen4 import SPEC, Qwen4Adapter
from pumita.core import ROLES, QuantizationConfig
from pumita.policies import plan_precision
from pumita.quantizers import matrix_bytes
from pumita.storage import read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("caldera", "captures", "uniform", "mixed"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.caldera.resolve() / "tools/convert"))
    import pumita_moe as converter

    counts = []
    for layer in range(SPEC.layers):
        receipt = read(args.captures / f"layer-{layer:02}.json")
        if receipt["layer"] != layer or sum(receipt["counts"]) != SPEC.top_k * receipt["tokens"]:
            raise ValueError(f"Bad teacher counts at layer {layer}")
        counts.append(receipt["counts"])
    for path, config in (
        (args.uniform, QuantizationConfig()),
        (args.mixed, QuantizationConfig("mixed-expert", 2.75)),
    ):
        plan = plan_precision(SPEC, counts, config)
        entries = []
        for key in SPEC.keys():
            matrices = {
                role: dict(codec=codec, bytes=matrix_bytes(*SPEC.shape(role), codec))
                for role, codec in zip(ROLES, plan.codecs(key), strict=True)
            }
            entries.append(dict(layer=key.layer, expert=key.expert, matrices=matrices))
        generated = converter.layout_text(dict(spec=asdict(SPEC), experts=entries))
        model, _ = converter.check_base(path, asdict(SPEC))
        converter.check_router(path, model, asdict(SPEC), Qwen4Adapter.router_sha256)
        if (
            not model.verify("experts.layout")
            or model.read("experts.layout") != generated
            or model.section("experts")[1] != plan.expert_bytes
        ):
            raise ValueError(f"Published layout mismatch for {config.policy}")
        print(
            json.dumps(
                dict(
                    policy=config.policy,
                    bytes=plan.expert_bytes,
                    bpw=plan.bpw,
                    experts=len(entries),
                    layout_sha256=sha256(generated).hexdigest(),
                )
            )
        )


if __name__ == "__main__":
    main()
