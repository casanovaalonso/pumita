import hashlib
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.verify_sources import REQUIRED, patch_bytes, verify_sources


class CMakeInventoryTests(unittest.TestCase):
    def test_registered_translation_units_are_locked(self):
        project = Path(__file__).resolve().parents[1]
        cmake = (project / "CMakeLists.txt").read_text(encoding="utf-8")
        units = set(re.findall(r"\b(?:src|tests)/(?:[a-zA-Z0-9_]+/)*[a-zA-Z0-9_]+\.cpp\b", cmake))
        self.assertIn("tests/qwen3_choices.cpp", units)
        self.assertIn("src/quant/codec.cpp", units)
        self.assertEqual(units - REQUIRED["project"], set())


def git(root, *args):
    return subprocess.check_output(["git", "-C", root, *args])


def digest(data):
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


class SourceLockTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.roots = {name: Path(tmp.name, name) for name in ("project", "llama")}
        p, l = self.roots.values()
        self.project, self.llama = p, l
        for root in (p, l):
            root.mkdir()
            git(root, "init", "-q")
            git(root, "config", "core.autocrlf", "false")
        # Exercise the production inventory shapes with tiny, synthetic file contents.
        for key, entries in REQUIRED.items():
            for name in entries:
                target = self.roots[key] / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"// fixture\n")
        (p / "a.comp").write_bytes(b'#include "b.glsl"\n')
        (p / "b.glsl").write_bytes(b'#include "c.glsl"\n')
        (p / "c.glsl").write_bytes(b"// shader\n")
        (p / "file.cpp").write_bytes(b'#include "local.h"\n')
        (p / "local.h").write_bytes(b"// local\n")
        (l / "reader.cpp").write_bytes(b"// base\n")
        self.commit(l)
        (l / "ggml/src/trellis2-table.inc").write_bytes(b"0.0f,\n" * 4096)
        git(l, "add", "ggml/src/trellis2-table.inc")
        patch = git(l, "diff", "--cached", "--binary")
        self.patch = "results/trellis-amd/trellis2-decode.patch"
        (p / self.patch).parent.mkdir(parents=True, exist_ok=True)
        (p / self.patch).write_bytes(patch)
        self.extension = "deps/reader-vulkan-luid.patch"
        (p / self.extension).parent.mkdir(exist_ok=True)
        (l / "reader.cpp").write_bytes(b"// base\n// identify\n")
        git(l, "add", "reader.cpp")
        extension = git(l, "diff", "--cached", "--binary", "--", "reader.cpp")
        (p / self.extension).write_bytes(extension)
        self.commit(p)
        files = {name: {path: digest((root / path).read_bytes())
                        for path in git(root, "ls-files", "-z").decode().split("\0") if path}
                 for name, root in self.roots.items()}
        self.lock = {
            "schema": 1, "files": files,
            "reader": {"repository": "https://example.org/reader.git",
                       "commit": git(l, "rev-parse", "HEAD").decode().strip(),
                       "identity_patch": {"path": self.extension, "sha256": digest(extension),
                                          "origin": "P03", "license": "MIT", "changes": "device ID"},
                       "patch": {"path": self.patch, "sha256": digest(patch),
                                 "origin": "local", "license": "MIT", "changes": "new table"}},
            "table": {"path": "ggml/src/trellis2-table.inc", "sha256_fp32le": digest(bytes(4096 * 4))},
        }

    @staticmethod
    def commit(root):
        git(root, "add", ".")
        git(root, "-c", "user.name=P01", "-c", "user.email=p01@example.org",
            "-c", "commit.gpgsign=false", "commit", "-qm", "base")

    def reject(self):
        with self.assertRaises(ValueError):
            verify_sources(self.lock, self.roots)

    def test_valid(self):
        self.assertIsNone(verify_sources(self.lock, self.roots))

    def test_missing_tracked_file(self):
        (self.llama / "ggml/src/trellis2-table.inc").unlink()
        self.reject()

    def test_local_header(self):
        git(self.project, "rm", "--cached", "-q", "local.h")
        self.reject()

    def test_indirect_shader_missing_from_inventory(self):
        del self.lock["files"]["project"]["c.glsl"]
        self.reject()

    def test_unidentified_patch(self):
        del self.lock["reader"]["patch"]["origin"]
        self.reject()

    def test_wrong_base(self):
        self.lock["reader"]["commit"] = "0" * 40
        self.reject()

    def test_table_bytes(self):
        self.lock["table"]["sha256_fp32le"] = "0" * 64
        self.reject()

    def test_unlisted_change(self):
        (self.llama / "other.h").write_bytes(b"surprise")
        self.reject()

    def test_changed_shader(self):
        (self.project / "c.glsl").write_bytes(b"// changed")
        self.reject()

    def test_patch_changed(self):
        (self.project / self.patch).write_bytes(b"bad")
        self.reject()

    def test_ignored_shadow_header(self):
        (self.llama / ".git/info/exclude").write_text("extra.h\n")
        (self.llama / "extra.h").write_bytes(b"// private header")
        self.reject()

    def test_snapshot_does_not_certify_git_state(self):
        git(self.llama, "rm", "--cached", "-q", "ggml/src/trellis2-table.inc")
        verify_sources(self.lock, self.roots, snapshot=True)
        self.reject()

    def test_empty_project(self):
        self.lock["files"]["project"] = {}
        self.reject()

    def test_missing_entry_point(self):
        del self.lock["files"]["project"]["tools/qwen3_optimize.py"]
        self.reject()

    def test_generation_and_gguf_sources_required(self):
        for path in ("tests/qwen3_generate.cpp", "tests/check_qwen3_generate.py",
                     "tests/gguf_staging.cpp", "tests/gguf_q8.cpp", "tests/gguf_contract.cpp",
                     "src/quant/gguf.hpp",
                     "cmake/EncoderAssets.cmake", "profiles/qwen3-8b-base.json",
                     "src/quant/cli.cpp", "src/quant/gguf_base.hpp", "src/quant/file_digest.hpp",
                     "src/quant/ffn_stream.hpp", "src/quant/trellis_stream.hpp",
                     "tests/gguf_base.cpp", "tests/gguf_digest.cpp", "tests/gguf_ffn.cpp",
                     "tests/gguf_trellis.cpp", "tests/test_package_roundtrip.py",
                     "tests/reference/compare_trellis.py", "tests/test_compare_trellis.py",
                     "src/quant/staging.hpp", "src/quant/q8_stream.hpp"):
            with self.subTest(path=path):
                self.assertIn(path, REQUIRED["project"])

    def test_fit_environment_locked(self):
        self.assertIn("requirements/fit-win.lock", REQUIRED["project"])
        del self.lock["files"]["project"]["requirements/fit-win.lock"]
        self.reject()

    def test_missing_reader_root(self):
        del self.lock["files"]["llama"]["CMakeLists.txt"]
        self.reject()

    def test_snapshot_rejects_each_missing_required_file(self):
        for tree, names in REQUIRED.items():
            entries = self.lock["files"][tree]
            for name in sorted(names):
                with self.subTest(tree=tree, name=name):
                    sha = entries.pop(name)
                    with self.assertRaisesRegex(ValueError, "missing required sources"):
                        verify_sources(self.lock, self.roots, snapshot=True)
                    entries[name] = sha

    def test_patch_export_normalizes_crlf(self):
        path = self.project / self.patch
        original = path.read_bytes()
        path.write_bytes(original.replace(b"\n", b"\r\n"))
        self.assertEqual(patch_bytes(self.lock, self.project),
                         original + (self.project / self.extension).read_bytes())

    def test_requires_id_extension(self):
        del self.lock["reader"]["identity_patch"]
        self.reject()

    def test_changed_id_extension(self):
        self.lock["reader"]["identity_patch"]["sha256"] = "0" * 64
        self.reject()

    def test_patch_hash_independent_of_inventory(self):
        self.lock["reader"]["patch"]["sha256"] = "0" * 64
        self.reject()
