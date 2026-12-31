"""CPU checks for reproducible Caldera build environment."""
import os
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments' / 'trellis_hip'))
import build_qwen_caldera as builder


class CleanBuildEnvironment(unittest.TestCase):
    def test_d275_prefill_is_independent_and_requires_support(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)/"CMakeCache.txt"
            option = "BASALT_H64_PREFILL_D275"
            for uniform, mixed in (("OFF", "ON"), ("ON", "OFF"), ("ON", "ON"), ("OFF", "OFF")):
                cache.write_text(f"BASALT_H64_PREFILL_EXACT:BOOL={uniform}\n{option}:BOOL={mixed}\n")
                builder.check_prefill(cache, uniform == "ON")
                builder.check_prefill(cache, mixed == "ON", option)
                with self.assertRaisesRegex(ValueError, option):
                    builder.check_prefill(cache, mixed == "OFF", option)
            for entry in ("", f"{option}:UNINITIALIZED=ON"):
                cache.write_text(entry)
                with self.assertRaisesRegex(ValueError, option):
                    builder.check_prefill(cache, True, option)

    def test_used_tree_must_own_shared_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp)
            engine = tree/"basalt.exe"
            engine.write_bytes(b"standard")
            builder.check_engine_owner(tree, engine)
            (tree/".ninja_log").touch()
            with self.assertRaisesRegex(ValueError, "fresh --out"):
                builder.check_engine_owner(tree, engine)
            (tree/"h64-config.json").write_text(json.dumps({"engine_sha256": builder.digest(engine)}))
            builder.check_engine_owner(tree, engine)
            engine.write_bytes(b"optimized")
            with self.assertRaisesRegex(ValueError, "fresh --out"):
                builder.check_engine_owner(tree, engine)

    def test_prefill_option_is_explicit_and_checked_on_every_configure(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)/"CMakeCache.txt"
            for exact in (True, False):
                value = "ON" if exact else "OFF"
                cache.write_text(f"BASALT_H64_PREFILL_EXACT:BOOL={value}\n")
                builder.check_prefill(cache, exact)
                with self.assertRaisesRegex(ValueError, "BASALT_H64_PREFILL_EXACT"):
                    builder.check_prefill(cache, not exact)
            for missing in ("", "BASALT_H64_PREFILL_EXACT:UNINITIALIZED=ON"):
                cache.write_text(missing)
                with self.assertRaisesRegex(ValueError, "Caldera revision"):
                    builder.check_prefill(cache, True)
            cache.write_text("BASALT_H64_PREFILL_EXACT:UNINITIALIZED=OFF")
            builder.check_prefill(cache, False)

    def test_inherited_build_flags_do_not_change_child_toolchain(self):
        injected = {key: 'contaminating-option' for key in (
            'CFLAGS', 'CXXFLAGS', 'CPPFLAGS', 'LDFLAGS', 'CL', '_CL_', 'LINK', '_LINK_',
            'CMAKE_TOOLCHAIN_FILE')}
        injected.update(INCLUDE='msvc-include', LIB='msvc-lib', LIBPATH='msvc-libpath')
        with tempfile.TemporaryDirectory() as tmp:
            sdk = Path(tmp)
            with patch.dict(os.environ, injected), patch.object(builder, 'check_sdk', return_value=sdk/'runtime'):
                for name in ('lib/llvm/bin/clang.exe', 'lib/llvm/bin/clang++.exe', 'lib/amdhip64.lib',
                             'bin/libhipblaslt.dll', 'bin/amd_comgr0702.dll', 'lib/cmake/hip/hip-config.cmake',
                             'lib/cmake/hipblaslt/hipblaslt-config.cmake'):
                    p = sdk/name
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.touch()
                (sdk/'lib/llvm/amdgcn/bitcode').mkdir(parents=True)
                env, _ = builder.toolchain(sdk)
                for key in injected.keys() - {'INCLUDE', 'LIB', 'LIBPATH'}:
                    self.assertFalse(key in env, key)
                self.assertEqual(env['INCLUDE'], 'msvc-include')
                self.assertEqual(env['LIB'], 'msvc-lib')
                self.assertEqual(env['LIBPATH'], 'msvc-libpath')
                self.assertEqual(os.environ['CFLAGS'], 'contaminating-option')


if __name__ == '__main__':
    unittest.main()
