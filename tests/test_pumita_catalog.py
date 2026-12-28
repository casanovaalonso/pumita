"""CPU-only catalog, offline installation and interrupted-download contracts."""

import hashlib
import io
import os
import tempfile
import unittest
from argparse import Namespace
from http.client import IncompleteRead
from pathlib import Path
from unittest.mock import patch

from pumita.cli import parser
from pumita.runtime import catalog, local
from pumita.runtime import serve_qwen_h64 as reader
from pumita.storage import atomic, canonical, digest, read


class CatalogTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.enterContext(patch.dict(os.environ, PUMITA_HOME=str(self.root), PUMITA_CALDERA=""))
        self.payload = b"sample"
        self.sha = hashlib.sha256(self.payload).hexdigest()
        self.enterContext(patch.dict(local.PACKS, {"2.75": ("d275", 6, self.sha, "revision")}))

    def args(self, **kwargs):
        return Namespace(**dict(dict(action="install", pack="qwen4:2.75", file=None, sha256=None,
                                    caldera=None, sdk=None, device=None, offline=False), **kwargs))

    def response(self, data, status=200, **headers):
        response = io.BytesIO(data)
        response.status, response.headers = status, headers
        return response

    def test_names_and_existing_views_share_catalog_pins(self):
        self.assertIs(reader.DIGESTS, catalog.DIGESTS)
        self.assertIs(reader.SDK_DLLS, catalog.SDK_DLLS)
        self.assertIs(local.PACKS, catalog.PACKS)
        for key in ("2.25", "2.75"):
            name = "qwen4:" + key
            self.assertEqual(catalog.normalize(name), key)
            self.assertEqual(parser().parse_args(["install", name, "--offline"]).pack, name)
            self.assertTrue(parser().parse_args(["install", name, "--offline"]).offline)
            self.assertIn(catalog.PACKS[key][3], catalog.download_identity(name)["url"])
        self.assertEqual(catalog.normalize("local"), "local")
        listing = local.run(Namespace(action="models"))
        self.assertEqual(listing["2.75"]["engine_requirements"]["codecs"], ("h64", "q4"))
        self.assertEqual(listing["2.75"]["engine_compatibility"], "not_probed")

    def test_alias_config_normalizes_without_losing_registration(self):
        path = self.root / "config.json"
        atomic(path, canonical(dict(models={"qwen4:2.75": "pack"}, active="qwen4:2.75")))
        cfg = local.load_config(path)
        self.assertEqual(cfg["models"], {"2.75": "pack"})
        self.assertEqual(cfg["active"], "2.75")

    def test_offline_missing_never_calls_preflight_or_network(self):
        with patch.object(local, "preflight", side_effect=AssertionError), patch.object(local, "urlopen") as get:
            with self.assertRaisesRegex(FileNotFoundError, "Offline"):
                local.run(self.args(offline=True))
            get.assert_not_called()

    def test_offline_reuses_alias_and_refuses_corrupt_existing_file(self):
        path = self.root / "already-downloaded.basalt"
        path.write_bytes(self.payload)
        with patch.object(local, "urlopen", side_effect=AssertionError):
            local.run(self.args(file=path, offline=True))
            self.assertEqual(read(self.root / "config.json")["active"], "2.75")
            path.write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                local.run(self.args(offline=True))

    def test_preflight_failure_precedes_download(self):
        with patch.object(local, "preflight", side_effect=ValueError("unsupported engine")), patch.object(local, "urlopen") as get:
            with self.assertRaisesRegex(ValueError, "unsupported engine"):
                local.run(self.args())
            get.assert_not_called()

    def test_partial_resume_has_pinned_url_and_journal(self):
        dest = self.root / "renamed.basalt"
        with patch.object(local, "urlopen", return_value=self.response(b"sam")):
            with self.assertRaisesRegex(ValueError, "incomplete"):
                local.download("qwen4:2.75", dest)
        journal = dest.with_name(dest.name + ".download.json")
        self.assertEqual(read(journal)["status"], "interrupted")
        response = self.response(b"ple", 206, **{"Content-Range": "bytes 3-5/6"})
        with patch.object(local, "urlopen", return_value=response) as get:
            local.download("2.75", dest)
            self.assertEqual(get.call_args.args[0].full_url, catalog.download_identity("2.75")["url"])
            self.assertEqual(get.call_args.args[0].get_header("Range"), "bytes=3-")
        self.assertEqual(dest.read_bytes(), self.payload)
        self.assertEqual(read(journal)["status"], "verified")

    def test_full_partial_can_be_recovered_offline(self):
        dest = self.root / "pack.basalt"
        dest.with_suffix(".partial").write_bytes(self.payload)
        with patch.object(local, "urlopen", side_effect=AssertionError):
            self.assertEqual(local.download("2.75", dest, offline=True), dest)

    def test_interrupted_http_preserves_offset_and_status(self):
        dest = self.root / "pack.basalt"
        dest.with_suffix(".partial").write_bytes(b"sam")
        with patch.object(local, "urlopen", side_effect=IncompleteRead(b"p")):
            with self.assertRaisesRegex(ValueError, "Transfer interrupted"):
                local.download("2.75", dest)
        journal = read(dest.with_name(dest.name + ".download.json"))
        self.assertEqual((journal["received"], journal["status"]), (3, "interrupted"))
        self.assertEqual(dest.with_suffix(".partial").read_bytes(), b"sam")

    def test_hash_failure_never_turns_into_an_automatic_retry(self):
        dest = self.root / "pack.basalt"
        with patch.object(local, "urlopen", return_value=self.response(b"broken")) as get:
            with self.assertRaisesRegex(ValueError, "hash verification"):
                local.download("2.75", dest)
            self.assertEqual(get.call_count, 1)
        with patch.object(local, "urlopen", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "Previous download failed"):
                local.download("2.75", dest)
        self.assertEqual(dest.with_suffix(".partial").read_bytes(), b"broken")

    def test_changed_journal_identity_refuses_network(self):
        dest = self.root / "pack.basalt"
        journal = dest.with_name(dest.name + ".download.json")
        atomic(journal, canonical(dict(schema="pumita-download-v1", identity={}, status="interrupted", received=0)))
        with patch.object(local, "urlopen", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "identity changed"):
                local.download("2.75", dest)

    def test_kit_environment_is_verified_and_persisted(self):
        root, sdk = self.root / "caldera", self.root / "sdk"
        files = {root / "bin/basalt.exe": b"engine", root / "serve/server.py": b"server",
                 root / "data/profiles/qwen4exp-40x256.prof": b"profile",
                 root / "bin/amdhip64_7.dll": b"runtime", sdk / "bin/amdhip64_7.dll": b"runtime",
                 sdk / "include/hip/hip_version.h":
                 b"#define HIP_VERSION_MAJOR 7\n#define HIP_VERSION_MINOR 2\n#define HIP_VERSION_PATCH 53211\n"}
        for path, data in files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        model = self.root / "model.basalt"
        model.write_bytes(self.payload)
        with (patch.dict(os.environ, PUMITA_CALDERA=str(root), HIP_PATH=str(sdk)),
              patch.dict(reader.DIGESTS, {reader.CONTROL: digest(root / "data/profiles/qwen4exp-40x256.prof")}),
              patch.object(reader, "verify_libraries") as libraries,
              patch.object(local, "urlopen", side_effect=AssertionError)):
            local.run(self.args(file=model, offline=True))
            libraries.assert_called_once()
        config = read(self.root / "config.json")
        self.assertEqual(config["caldera"], str(root.resolve()))
        self.assertEqual(config["sdk"], str(sdk.resolve()))
        with patch.dict(os.environ, HIP_PATH="", PUMITA_CALDERA=""):
            self.assertEqual(local.hip_root(), sdk.resolve())

    def test_kit_doctor_before_registration_never_writes_or_claims_load(self):
        with (
            patch.dict(os.environ, PUMITA_CALDERA="kit"),
            patch.object(local, "hip_root", return_value=self.root),
            patch.object(local, "devices", return_value={0: {}}),
            patch.object(local, "preflight", return_value=dict(caldera="kit", engine_sha256=self.sha)) as probe,
        ):
            info = local.run(Namespace(action="doctor"))
        self.assertTrue(probe.call_args.kwargs["probe"])
        self.assertFalse(info["engine_verified"])
        self.assertFalse((self.root / "config.json").exists())


if __name__ == "__main__":
    unittest.main()
