"""Preserve upstream notices verbatim from the LF-normalized reader lock."""
from hashlib import sha256
import json
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]


class Notices(unittest.TestCase):
    def test_upstream_text_and_revisions(self):
        lock = json.loads((ROOT / "deps/sources.lock.json").read_bytes())
        text = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
        notices = re.findall(r"^~~~text\n(.*?)^~~~$", text, flags=re.MULTILINE | re.DOTALL)
        self.assertEqual(len(notices), 2)
        for key, block in zip(("LICENSE", "ggml/src/ggml-vulkan/vulkan-shaders/LICENSE.lookatmyquant"),
                              notices, strict=True):
            self.assertEqual(sha256(block.encode()).hexdigest(), lock["files"]["llama"][key])
        reader = lock["reader"]
        ref = reader["reference"]
        self.assertIn(f"]({reader['repository'].removesuffix('.git')}/tree/{reader['commit']})", text)
        self.assertIn(f"]({ref['repository']}/tree/{ref['commit']}/{ref['path']})", text)
        for key in ("patch", "identity_patch"):
            self.assertIn(f"]({reader[key]['path']})", text)
