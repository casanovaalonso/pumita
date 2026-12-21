import os
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_extract import TEST_SPEC, build_repo, extract


class TestPublication(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.out = Path(temporary.name)
        self.layer = self.out / "l5"
        self.repo, _ = build_repo()
        self.extract()
        (self.layer / "legacy.bin").write_bytes(b"legacy")
        self.original = self.snapshot()
        spine = bytearray(self.repo.files["spine.safetensors"])
        header_len, = struct.unpack_from("<Q", spine)
        spine[8 + header_len] ^= 0xFF
        self.repo.add("spine.safetensors", bytes(spine))

    def extract(self):
        return extract.extract_layer(
            "https://hf.test/repo/resolve/rev1", (5,), out=self.out,
            fetch=self.repo, block_spec=TEST_SPEC, strict_seeds=False,
        )

    def snapshot(self):
        return {
            path.relative_to(self.layer): path.read_bytes()
            for path in self.layer.rglob("*")
            if path.is_file()
        }

    def test_preserves_unrelated_backup(self):
        previous = self.out / ".l5-previous"
        previous.mkdir()
        sentinel = previous / "personal.txt"
        sentinel.write_bytes(b"keep")
        with self.assertRaises(extract.ExtractError):
            self.extract()
        self.assertEqual(sentinel.read_bytes(), b"keep")

    def test_preserves_unrelated_journal(self):
        journal = self.out / ".l5.transaction"
        journal.write_bytes(b"keep")
        with self.assertRaises(extract.ExtractError):
            self.extract()
        self.assertEqual(journal.read_bytes(), b"keep")

    def test_second_tensor_failure_keeps_versions_separate(self):
        real_replace = os.replace
        def fail_second(src, dst):
            if Path(dst).parent.name == "candidate" and Path(dst).name == "layers.5.router_biases":
                raise OSError("second tensor")
            real_replace(src, dst)
        with patch.object(extract.os, "replace", side_effect=fail_second):
            with self.assertRaisesRegex(OSError, "second tensor"):
                self.extract()
        self.assertEqual(self.snapshot(), self.original)

    def test_missing_spine_file_entry(self):
        manifest = json.loads(self.repo.files["manifest.json"])
        del manifest["files"]["spine.safetensors"]
        self.repo.add("manifest.json", json.dumps(manifest).encode())
        with self.assertRaisesRegex(extract.ExtractError, "spine.safetensors"):
            self.extract()

    def test_temporary_table_corruption(self):
        write = extract._write_atomic
        def faulty(path, data):
            write(path, b"bad" if path.name == "lm8.f16.bin" else data)
        with patch.object(extract, "_write_atomic", side_effect=faulty):
            with self.assertRaisesRegex(extract.ExtractError, "lm8"):
                self.extract()
        self.assertEqual(self.snapshot(), self.original)

    def test_index_failure_preserves_previous_extraction(self):
        real_replace = os.replace

        def fail_index(src, dst):
            if Path(dst).name == "index.json":
                raise OSError("simulated failure writing index")
            real_replace(src, dst)

        with patch.object(extract.os, "replace", side_effect=fail_index):
            with self.assertRaisesRegex(OSError, "simulated failure"):
                self.extract()
        self.assertEqual(self.snapshot(), self.original)

    def test_candidate_rename_failure_restores_previous_layer(self):
        real_replace = os.replace

        def fail_swap(src, dst):
            if Path(src).name == "candidate" and Path(dst) == self.layer:
                raise OSError("simulated failure publishing layer")
            real_replace(src, dst)

        with patch.object(extract.os, "replace", side_effect=fail_swap):
            with self.assertRaisesRegex(OSError, "simulated failure"):
                self.extract()
        self.assertEqual(self.snapshot(), self.original)
        self.assertFalse((self.out / ".l5-previous").exists())

    def test_recovers_interrupted_rename_before_fetching_metadata(self):
        # Simulate termination between the two rename operations.
        previous = self.out / ".l5-previous"
        extract._journal(self.layer).write_bytes(str(self.layer.stat().st_ino).encode())
        self.layer.rename(previous)

        def fail_fetch(*args):
            self.assertEqual(self.snapshot(), self.original)
            raise OSError("end test before reading metadata")

        self.repo = fail_fetch
        with self.assertRaisesRegex(OSError, "end test"):
            self.extract()
        self.assertFalse(previous.exists())

    def test_publication_preserves_unreplaced_files(self):
        self.extract()
        current = self.snapshot()
        self.assertEqual(current[Path("legacy.bin")], b"legacy")
        self.assertNotEqual(current[Path("layers.5.gate.weight")],
                            self.original[Path("layers.5.gate.weight")])
        self.assertFalse((self.out / ".l5-previous").exists())
