"""Fictitious P06 dossiers only. No weights, GPU, downloads or native execution."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

from scripts.release_gate import can_promote, load_report


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def digest(data):
    return sha256(data).hexdigest()


def stamp(days):
    return (datetime.now(timezone.utc) + timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")


def seal(report):
    manifest = report["manifest"]
    manifest["sha256"] = {k: digest(v) for k, v in report["files"].items()}
    review = manifest.pop("review")
    review["subject_sha256"] = digest(encoded(manifest))
    manifest["review"] = review


def fixture(profile="fisher-e"):
    bins = {"quant-amd.exe": b"synthetic converter", "reader.dll": b"synthetic reader"}
    if profile == "fisher-e":
        bins["fit.bin"] = b"synthetic adjustment"
    archive = BytesIO()
    with ZipFile(archive, "w") as z:
        z.writestr("quant-amd.exe", bins["quant-amd.exe"])
    files = {name: data for name, data in bins.items() if name != "quant-amd.exe"}
    files.update({"core.zip": archive.getvalue(), "limitations.md": b"simulated limitations",
             "reproduce.md": b"simulated steps", "notices.txt": b"simulated attribution",
             "prior-reader.bin": b"previous reader", "known.bin": b"synthetic known sample"})
    target = dict(profile=profile, source="a"*40, reader_commit="b"*40,
                  format="Trellis2", system="Windows x64", gpu="AMD Radeon RX 9070 XT",
                  device_uuid="a1"*16, driver="32.0.32031.5009",
                  binaries={name: digest(data) for name, data in bins.items()},
                  zip_sha256=digest(files["core.zip"]))
    subject = digest(encoded(target))
    inventory = dict(target_sha256=subject, status="approved", publishable=True, blockers=[],
                     notices_sha256=digest(files["notices.txt"]),
                     components={name: dict(version="1.0", sha256=digest(data), license="MIT",
                                            redistribution="approved") for name, data in bins.items()})
    files["inventory.json"] = encoded(inventory)
    checks = """format clean_build static_analysis cpu oracles synthetic negative shaders
                vulkan reader_parity stability clean_install offline_conversion
                independent_reproduction license_review rollback p05""".split()
    if profile == "fisher-e":
        checks += ["rocm", "fit", "authorized_evaluation", "v06", "method_review"]
        files["card.md"] = b"synthetic model card"
        files["decision.json"] = encoded(dict(target_sha256=subject, confirmatory=True,
                                               method="approved", product="approved",
                                               card_sha256=digest(files["card.md"])))
    runs = {check: dict(run_id=f"run-{i}", status="passed", target_sha256=subject,
                        completed_at=stamp(-2), valid_until=stamp(3)) for i, check in enumerate(checks)}
    runs["rollback"].update(reader_sha256=digest(files["prior-reader.bin"]), prior_format="prior",
                            expected_sha256=digest(files["known.bin"]), observed_sha256=digest(files["known.bin"]))
    files["runs.json"] = encoded(runs)
    report = dict(files=files, manifest=dict(schema="p06-simulation-v1", target=target,
                  owner="release-owner", owner_decision="approved", valid_until=stamp(2),
                  review=dict(reviewer="independent", decision="approved", reviewed_at=stamp(-1))))
    seal(report)
    return report


def mutate(report, name, edit):
    data = json.loads(report["files"][name])
    edit(data)
    report["files"][name] = encoded(data)
    seal(report)


class ReleaseGate(unittest.TestCase):
    def test_missing_hardware_result(self):
        report = fixture()
        mutate(report, "runs.json", lambda runs: runs.pop("rocm"))
        self.assertFalse(can_promote(report, "fisher-e"))

    def test_missing_or_unproven(self):
        for state in ("skipped", "failed", "unknown", "inconclusive", True):
            with self.subTest(state=state):
                report = fixture()
                mutate(report, "runs.json", lambda runs: runs["vulkan"].update(status=state))
                self.assertFalse(can_promote(report, "fisher-e"))

    def test_base_independent(self):
        report = fixture("qwen3-8b-base")
        self.assertTrue(can_promote(report, "qwen3-8b-base"))
        self.assertFalse(can_promote(report, "fisher-e"))
        self.assertFalse(can_promote(fixture(), "qwen3-8b-base"))
        self.assertFalse(can_promote({}, "unknown"))

    def test_expired_missing_future_or_invalid_time(self):
        for value in (stamp(-1), None, "", "never", "2026-02-31T12:00:00Z"):
            report = fixture()
            report["manifest"]["valid_until"] = value
            seal(report)
            self.assertFalse(can_promote(report, "fisher-e"))
        for changes in (dict(valid_until=stamp(-1)), dict(completed_at=stamp(1)),
                        dict(valid_until=None), dict(completed_at=stamp(5))):
            report = fixture()
            mutate(report, "runs.json", lambda runs: runs["reader_parity"].update(changes))
            self.assertFalse(can_promote(report, "fisher-e"))

    def test_wrong_target_after_resealing(self):
        for key in ("driver", "device_uuid", "source", "reader_commit", "format", "system", "gpu"):
            report = fixture()
            report["manifest"]["target"][key] = "1" * len(report["manifest"]["target"][key])
            seal(report)
            self.assertFalse(can_promote(report, "fisher-e"), key)
        report = fixture()
        mutate(report, "runs.json", lambda runs: runs["stability"].update(target_sha256="b"*64))
        self.assertFalse(can_promote(report, "fisher-e"))

    def test_binary_changed(self):
        report = fixture()
        report["files"]["core.zip"] += b"modified"
        seal(report)
        self.assertFalse(can_promote(report, "fisher-e"))

    def test_package_and_license(self):
        for changes in (dict(status="local_trial"), dict(publishable=False), dict(publishable=1),
                        dict(blockers=["license_review_pending"]), dict(components={})):
            report = fixture()
            mutate(report, "inventory.json", lambda inv: inv.update(changes))
            self.assertFalse(can_promote(report, "fisher-e"))
        for changes in (dict(license="unknown"), dict(redistribution="pending"), dict(version="")):
            report = fixture()
            mutate(report, "inventory.json", lambda inv: inv["components"]["reader.dll"].update(changes))
            self.assertFalse(can_promote(report, "fisher-e"))

    def test_inconclusive_or_development_only(self):
        for changes in (dict(product="inconclusive"), dict(method="rejected"), dict(confirmatory=False)):
            report = fixture()
            mutate(report, "decision.json", lambda decision: decision.update(changes))
            self.assertFalse(can_promote(report, "fisher-e"))

    def test_approval_and_recovery(self):
        report = fixture()
        report["manifest"]["review"]["reviewer"] = "Release-Owner"
        self.assertFalse(can_promote(report, "fisher-e"))
        report = fixture()
        mutate(report, "runs.json", lambda runs: runs["rollback"].update(observed_sha256="0"*64))
        self.assertFalse(can_promote(report, "fisher-e"))
        report = fixture()
        report["manifest"]["valid_until"] = stamp(20)
        self.assertFalse(can_promote(report, "fisher-e"))

    def test_review_order_and_run_reuse(self):
        for changes in (dict(completed_at=stamp(0)), dict(run_id="run-0"), dict(run_id="RUN-0")):
            report = fixture()
            mutate(report, "runs.json", lambda runs: runs["vulkan"].update(changes))
            self.assertFalse(can_promote(report, "fisher-e"))
        report = fixture()
        report["manifest"]["review"]["reviewer"] = " release-owner "
        self.assertFalse(can_promote(report, "fisher-e"))

    def test_rollback_requires_distinct_reader_even_with_same_format(self):
        report = fixture()
        mutate(report, "runs.json", lambda runs: runs["rollback"].update(prior_format="Trellis2"))
        self.assertTrue(can_promote(report, "fisher-e"))
        data = report["files"]["reader.dll"]
        report["files"]["prior-reader.bin"] = data
        for fmt in ("Trellis2", "older"):
            mutate(report, "runs.json", lambda runs: runs["rollback"].update(
                prior_format=fmt, reader_sha256=digest(data)))
            self.assertFalse(can_promote(report, "fisher-e"))

    def test_unreadable_document(self):
        report = fixture()
        report["files"]["limitations.md"] = b"\0\n\t"
        seal(report)
        self.assertFalse(can_promote(report, "fisher-e"))

    def test_separate_reader_and_fit(self):
        for name in ("reader.dll", "fit.bin"):
            report = fixture()
            report["files"][name] += b"modified"
            seal(report)
            self.assertFalse(can_promote(report, "fisher-e"))
        report = fixture()
        del report["files"]["fit.bin"]
        seal(report)
        self.assertFalse(can_promote(report, "fisher-e"))

    def test_unexpected_and_missing_zip_members(self):
        import scripts.release_gate as gate
        for member in ("reader.dll", "../quant-amd.exe", "wrong.exe"):
            report = fixture()
            files = report["files"]
            target = report["manifest"]["target"]
            buf = BytesIO()
            with ZipFile(buf, "w") as archive:
                archive.writestr(member, b"synthetic converter")
            files["core.zip"] = buf.getvalue()
            target["zip_sha256"] = digest(buf.getvalue())
            inv = json.loads(files["inventory.json"])
            inv["target_sha256"] = digest(encoded(target))
            files["inventory.json"] = encoded(inv)
            with self.assertRaisesRegex(ValueError, "ZIP"):
                gate.check_inventory(files, target, inv["target_sha256"])

    def test_cli_and_disk_integrity(self):
        report = fixture()
        self.assertTrue(can_promote(report, "fisher-e"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, data in report["files"].items():
                (root / name).write_bytes(data)
            manifest = root / "release.json"
            manifest.write_bytes(encoded(report["manifest"]))
            cli = Path(__file__).resolve().parents[1] / "scripts/check-release.py"
            def run():
                return subprocess.run([sys.executable, "-B", cli, "--manifest", manifest,
                                       "--profile", "fisher-e"], capture_output=True, text=True)
            self.assertTrue(can_promote(load_report(manifest), "fisher-e"))
            result = run()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("publishable=false", result.stdout)
            (root / "card.md").write_bytes(b"changed")
            result = run()
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("card.md", result.stderr)
            (root / "runs.json").unlink()
            self.assertNotEqual(run().returncode, 0)
            manifest.write_text('{"schema":"one","schema":"two"}')
            self.assertNotEqual(run().returncode, 0)
