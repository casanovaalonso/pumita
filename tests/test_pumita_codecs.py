"""CPU checks for shared wire geometry, selected binaries and unchanged receipts."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pumita import cli
from pumita.core import CalibrationStats, ModelSpec, QuantizationConfig
from pumita.policies import plan_precision
from pumita.quantizers import (
    HipQuantizer,
    codec_spec,
    encoder_libraries,
    matrix_bytes,
    validate_encoder_library,
    validate_scales,
)
from pumita.storage import digest, fingerprint


class CodecContracts(unittest.TestCase):
    def test_raw_geometry_and_invalid_codec(self):
        for name, size, library in (("h64", 18, "trellis_tiled.dll"), ("q4", 34, "qwen_mixed_probe.dll")):
            spec = codec_spec(name)
            self.assertEqual((spec.block_weights, spec.block_bytes, spec.library), (64, size, library))
            self.assertEqual(matrix_bytes(3, 128, name), 6 * size)
            good = (b"\x00\x3c" + bytes(size - 2)) * 2
            validate_scales(good, name, "fixture")
            with self.assertRaises(ValueError):
                validate_scales(good[:size] + b"\x00\x7c" + bytes(size - 2), name, "fixture")
        for codec in ("other", None, []):
            with self.assertRaises(ValueError):
                matrix_bytes(1, 64, codec)

    def test_plan_selects_only_real_required_libraries(self):
        for roles in (("gate", "up", "down"), ("up", "down")):
            spec = ModelSpec(1, 2, 64, 64, 1, roles)
            for bpw, expected in ((2.25, ("trellis_tiled.dll",)),
                                  (4.25, ("qwen_mixed_probe.dll",)),
                                  (2.75, ("qwen_mixed_probe.dll", "trellis_tiled.dll"))):
                policy = "uniform" if bpw == 2.25 else "mixed-expert"
                plan = plan_precision(spec, [[1, 1]], QuantizationConfig(policy, bpw))
                self.assertEqual(tuple(p.name for p in encoder_libraries(Path("encoders"), plan)), expected)

    def test_abi_validation_stays_in_quantizers(self):
        validate_encoder_library(Path("qwen_mixed_probe.dll"), SimpleNamespace(qwen_pack_q4=lambda: None))
        with self.assertRaisesRegex(ValueError, "qwen_pack_q4"):
            validate_encoder_library(Path("qwen_mixed_probe.dll"), object())
        valid = SimpleNamespace(trellis_mode=lambda: 2, trellis_ablation=lambda: 3)
        validate_encoder_library(Path("trellis_tiled.dll"), valid)
        for module in (object(), SimpleNamespace(trellis_mode=lambda: 2, trellis_ablation=lambda: 2)):
            with self.assertRaisesRegex(ValueError, "refined circular H64"):
                validate_encoder_library(Path("trellis_tiled.dll"), module)
        with self.assertRaises(ValueError):
            validate_encoder_library(Path("invented.dll"), valid)

    def test_construction_and_selection_are_lazy(self):
        with patch("pumita.quantizers._quantizer.ct.CDLL") as load:
            with HipQuantizer("missing-encoders", "missing-table"):
                spec = ModelSpec(1, 1, 64, 64, 1)
                plan = plan_precision(spec, [[1]], QuantizationConfig())
                encoder_libraries(Path("missing-encoders"), plan)
            load.assert_not_called()

    def test_cli_preserves_experimental_and_publication_fingerprints(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runtime, table = root / "runtime.dll", root / "table"
            runtime.write_bytes(b"runtime")
            table.write_bytes(b"table")
            for name in ("qwen_mixed_probe.dll", "trellis_tiled.dll"):
                (root / name).write_bytes(name.encode())
            spec = ModelSpec(1, 2, 64, 64, 1)
            provenance = dict(checkpoint={"weights": "a" * 64}, router_sha256="b" * 64,
                              capture_identity="c" * 64)
            for bpw in (2.25, 2.75, 4.25):
                config = QuantizationConfig("uniform" if bpw == 2.25 else "mixed-expert", bpw)
                plan = plan_precision(spec, [[1, 1]], config)
                # The pre-refactor CLI's selection and fingerprint are an independent oracle.
                names = []
                if plan.q4_matrices:
                    names.append("qwen_mixed_probe.dll")
                if plan.q4_matrices < 3 * spec.layers * spec.experts:
                    names.append("trellis_tiled.dll")
                artifacts = {name: digest(root / name) for name in names}
                for publishable in (False, True):
                    with self.subTest(bpw=bpw, publishable=publishable):
                        stats = CalibrationStats(spec, "c" * 64, [[1, 1]],
                                                 "publishable" if publishable else "experimental",
                                                 provenance if publishable else None)
                        args = SimpleNamespace(encoder_dir=root, output=root / "out", publishable=publishable,
                                               device=None, batch_size=1)
                        source = SimpleNamespace(spec=spec, identity=stats.identity)
                        abi = SimpleNamespace(trellis_mode=lambda: 2, trellis_ablation=lambda: 3,
                                              qwen_pack_q4=lambda: None)
                        with (patch.object(cli, "level_table", return_value=table),
                              patch.object(cli, "_adapter", return_value=source),
                              patch.object(cli.local, "hip_root", return_value=root),
                              patch.object(cli.local, "select_device", return_value=0),
                              patch.object(cli.local, "engine_env", return_value={}),
                              patch("pumita.runtime.qwen_hip_sdk.load_runtime",
                                    return_value=(SimpleNamespace(_name=str(runtime)), 721)),
                              patch("pumita.runtime.qwen_hip_sdk.check_encoder_imports", return_value=abi) as load,
                              patch.object(cli, "HipQuantizer"),
                              patch.object(cli, "quantize", return_value=SimpleNamespace(fingerprint="result")) as encode):
                            cli._run_encoder(args, stats, config, plan)
                        self.assertEqual([call.args[0].name for call in load.call_args_list], names)
                        expected = (dict(artifacts={**artifacts, "hip-runtime": digest(runtime)},
                                         recipe="pumita-ldlq-v1") if publishable else
                                    dict(dlls=artifacts, hip=721, runtime=digest(runtime), table=digest(table), recipe=1))
                        self.assertEqual(encode.call_args.kwargs["encoder_identity"], fingerprint(expected))
                        self.assertEqual(set(encode.call_args.kwargs["encoder_files"]), {*names, "hip-runtime"})


if __name__ == "__main__":
    unittest.main()
