"""CPU checks for reproducible Caldera build environment."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments' / 'trellis_hip'))
import build_qwen_caldera as builder


class CleanBuildEnvironment(unittest.TestCase):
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
