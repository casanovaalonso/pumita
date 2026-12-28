"""CPU-only adversarial tests for the Windows Pumita kit."""

import base64
import csv
import hashlib
import importlib.util
import io
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('bundle_pumita', ROOT / 'scripts/bundle_pumita.py')
bundle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bundle)


def wheel(path, *, missing_record_entry=False, duplicate=False):
    files = {'pumita/__init__.py': b'', 'pumita/levels/levels.f32le': b'levels.f32le',
             'pumita-1.0.dist-info/METADATA': b'Metadata-Version: 2.1\n',
             'pumita-1.0.dist-info/WHEEL': b'Wheel-Version: 1.0\n'}
    record = 'pumita-1.0.dist-info/RECORD'
    data = io.StringIO(newline='')
    writer = csv.writer(data, lineterminator='\n')
    for name, value in files.items():
        if missing_record_entry and name == 'pumita/__init__.py':
            continue
        digest = base64.urlsafe_b64encode(hashlib.sha256(value).digest()).rstrip(b'=').decode()
        writer.writerow((name, 'sha256=' + digest, str(len(value))))
    writer.writerow((record, '', ''))
    with ZipFile(path, 'w', ZIP_DEFLATED) as z:
        for name, value in files.items():
            z.writestr(name, value)
        z.writestr(record, data.getvalue())
        if duplicate:
            z.writestr('PUMITA/__init__.py', b'other')


def runtime(path, *, extra=(), omit=None):
    files = {'bin/basalt.exe': b'exe', 'serve/server.py': b'python',
             'data/profiles/qwen4exp-40x256.prof': b'profile'}
    with ZipFile(path, 'w', ZIP_DEFLATED) as z:
        for name, value in files.items():
            if name != omit:
                z.writestr('basalt/' + name, value)
        for name in extra:
            z.writestr(name, b'evil')


class BundleTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.build = self.root / 'build'
        (self.build / 'dist').mkdir(parents=True)
        (self.build / 'encoders').mkdir()
        files = {}
        for name in ('trellis_tiled.dll', 'qwen_mixed_probe.dll', 'levels.f32le'):
            data = name.encode()
            (self.build / 'encoders' / name).write_bytes(data)
            files[name] = hashlib.sha256(data).hexdigest()
        (self.build / 'pumita-native.json').write_text(
            json.dumps(dict(schema='pumita-native-build-v1', files=files)))
        self.runtime = self.build / 'dist/basalt-test-windows-x64-h64.zip'
        runtime(self.runtime)
        self.wheel = self.root / 'pumita-1.0-py3-none-any.whl'
        wheel(self.wheel)
        self.out = self.root / 'kit.zip'

    def test_valid_bundle_has_complete_matching_manifest_and_launcher(self):
        bundle.bundle(self.wheel, self.build, self.out)
        with ZipFile(self.out) as z:
            names = set(z.namelist())
            checks = z.read('Pumita/SHA256SUMS').decode().splitlines()
            self.assertEqual(len(checks), len(names) - 1)
            for line in checks:
                digest, name = line.split('  ', 1)
                self.assertEqual(hashlib.sha256(z.read('Pumita/' + name)).hexdigest(), digest)
            launcher = z.read('Pumita/pumita.cmd').decode()
            for field in ('PUMITA_HOME', 'PUMITA_CALDERA', '.pumita-sdk', 'HIP_PATH',
                          'PYTHONDONTWRITEBYTECODE', 'PYTHONPYCACHEPREFIX', 'set "HIP_PATH="'):
                self.assertIn(field, launcher)
        original = self.out.read_bytes()
        with self.assertRaises(FileExistsError):
            bundle.bundle(self.wheel, self.build, self.out)
        self.assertEqual(self.out.read_bytes(), original)

    def test_kit_documentation_resolves_and_keeps_source_references(self):
        with ZipFile(self.runtime, 'a') as z:
            z.writestr('basalt/docs/guide.md', '[Reader](../src/reader.cpp)\n[Help](help.md)')
            z.writestr('basalt/docs/help.md', '# Help')
        bundle.bundle(self.wheel, self.build, self.out)
        with ZipFile(self.out) as z:
            self.assertGreater(bundle.pumita_docs.check_zip(z), 3)
            doc = z.read('Pumita/caldera/docs/guide.md').decode()
            self.assertIn('Caldera source tree, `src/reader.cpp`', doc)
            self.assertIn('[Help](help.md)', doc)
            self.assertIn(b'](docs/pumita-api.md)', z.read('Pumita/START.md'))
            self.assertIn(b'](../START.md)', z.read('Pumita/docs/pumita-api.md'))
            self.assertEqual(z.read('Pumita/examples/chat.py'), (ROOT / 'examples/chat.py').read_bytes())

    def test_missing_runtime_guide_prevents_publishing_zip(self):
        with ZipFile(self.runtime, 'a') as z:
            z.writestr('basalt/docs/guide.md', '[Help](missing.md)')
        with self.assertRaisesRegex(ValueError, 'missing offline target'):
            bundle.bundle(self.wheel, self.build, self.out)
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.root.glob('*.partial')))

    def test_doc_guard_rejects_bad_anchor_bad_plan_and_unsafe_input(self):
        docs = bundle.pumita_docs
        with self.assertRaisesRegex(ValueError, 'unknown section'):
            docs.links({'index.md': '[jump](#missing)'}, lambda _: True)
        with self.assertRaisesRegex(ValueError, 'byte budget'):
            docs.check_plan(dict(payload_bytes=270335))
        tutorial = (ROOT / 'docs/pumita-quickstart.md').read_text(encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Unexpected eight-expert'):
            docs.planner(tutorial.replace('--output stats.json', '--output ../outside.json'))

    def test_directory_cannot_replace_required_runtime_file(self):
        for name in ('bin/basalt.exe', 'serve/server.py', 'data/profiles/qwen4exp-40x256.prof'):
            with self.subTest(name=name):
                runtime(self.runtime, omit=name, extra=('basalt/' + name + '/',))
                output = self.root / (Path(name).name + '.zip')
                with self.assertRaisesRegex(ValueError, 'required runtime files'):
                    bundle.bundle(self.wheel, self.build, output)
                self.assertFalse(output.exists())
                self.assertFalse(list(self.root.glob('*.partial')))

    def test_bad_runtime_paths_missing_files_and_truncation_are_atomic(self):
        for extra, omit in (((('basalt/../escape',), None)), ((('basalt/bin/BASALT.exe',), None)),
                            ((('second/file',), None)), (((), 'serve/server.py'))):
            with self.subTest(extra=extra, omit=omit):
                runtime(self.runtime, extra=extra, omit=omit)
                with self.assertRaises(ValueError):
                    bundle.bundle(self.wheel, self.build, self.out)
                self.assertFalse(self.out.exists())
                self.assertFalse(list(self.root.glob('*.partial')))
        runtime(self.runtime)
        self.runtime.write_bytes(self.runtime.read_bytes()[:-20])
        with self.assertRaises(Exception):
            bundle.bundle(self.wheel, self.build, self.out)
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.root.glob('*.partial')))

    def test_wheel_missing_record_duplicate_and_truncation_are_rejected(self):
        for options in ({'missing_record_entry': True}, {'duplicate': True}):
            with self.subTest(options=options):
                wheel(self.wheel, **options)
                with self.assertRaises(ValueError):
                    bundle.bundle(self.wheel, self.build, self.out)
                self.assertFalse(self.out.exists())
        wheel(self.wheel)
        self.wheel.write_bytes(self.wheel.read_bytes()[:-10])
        with self.assertRaises(Exception):
            bundle.bundle(self.wheel, self.build, self.out)
        self.assertFalse(self.out.exists())

    def test_native_report_must_cover_actual_encoder_artifacts(self):
        report = self.build / 'pumita-native.json'
        original = json.loads(report.read_text())
        for bad in (dict(schema='pumita-native-build-v1', files={}),
                    dict(schema='pumita-native-build-v1', files={**original['files'],
                         'trellis_tiled.dll': '0' * 64})):
            report.write_text(json.dumps(bad))
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bundle.bundle(self.wheel, self.build, self.out)
            self.assertFalse(self.out.exists())
        for raw in ('{"schema":NaN}', '{"schema":1e999}', '{"a":1,"a":2}'):
            report.write_text(raw)
            with self.assertRaisesRegex(ValueError, 'Non-finite|duplicate JSON'):
                bundle.bundle(self.wheel, self.build, self.out)
        report.unlink()
        with self.assertRaises(FileNotFoundError):
            bundle.bundle(self.wheel, self.build, self.out)
        self.assertFalse(self.out.exists())

    def test_native_table_must_match_installed_table(self):
        report = self.build / 'pumita-native.json'
        native = json.loads(report.read_text())
        table = self.build / 'encoders/levels.f32le'
        table.write_bytes(b'different')
        native['files'][table.name] = hashlib.sha256(table.read_bytes()).hexdigest()
        report.write_text(json.dumps(native))
        with self.assertRaisesRegex(ValueError, 'Different H64 tables'):
            bundle.bundle(self.wheel, self.build, self.out)
        self.assertFalse(self.out.exists())

    def test_offline_dependencies_are_exact_and_pinned(self):
        dep = self.root / 'deps'
        dep.mkdir()
        path = dep / 'sample-1.0-cp312-win_amd64.whl'
        data = b'wheel'
        lock = f'sample==1.0 --hash=sha256:{hashlib.sha256(data).hexdigest()}'.encode()
        with self.assertRaisesRegex(ValueError, 'Missing dependency'):
            list(bundle.locked_wheels(dep, lock))
        path.write_bytes(data)
        self.assertEqual(list(bundle.locked_wheels(dep, lock)), [(path.name, data)])
        path.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Unexpected dependency'):
            list(bundle.locked_wheels(dep, lock))
        with self.assertRaisesRegex(ValueError, 'Unexpected dependency'):
            bundle.bundle(self.wheel, self.build, self.out, dep)
        self.assertFalse(self.out.exists())

    @unittest.skipUnless(shutil.which('pwsh'), 'PowerShell 7 required')
    def test_setup_identifies_missing_development_sdk_files_before_creating_venv(self):
        bundle.bundle(self.wheel, self.build, self.out)
        with ZipFile(self.out) as archive:
            archive.extractall(self.root / 'extracted')
        kit = self.root / 'extracted/Pumita'
        sdk = self.root / 'SDK with spaces'
        sdk.mkdir()
        for marker in ('bin/amdhip64_7.dll', 'include/hip/hip_version.h', 'bin/hipInfo.exe'):
            with self.subTest(marker=marker):
                result = subprocess.run(['pwsh', '-NoProfile', '-File', str(kit / 'setup.ps1'),
                                         '-Sdk', str(sdk)], capture_output=True, text=True, timeout=20)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(Path(marker).name, result.stderr)
                self.assertIn('-Sdk', result.stderr)
                self.assertFalse((kit / '.venv').exists())
                self.assertFalse((kit / '.pumita-sdk').exists())
                path = sdk / marker
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'placeholder')

    @unittest.skipUnless(shutil.which('pwsh'), 'PowerShell 7 required')
    def test_setup_refuses_bad_checksum_paths_before_install(self):
        kit = self.root / 'setup'
        kit.mkdir()
        sdk = self.root / 'sdk/bin'
        sdk.mkdir(parents=True)
        (sdk / 'amdhip64_7.dll').write_bytes(b'dll')
        script = kit / 'setup.ps1'
        script.write_bytes((ROOT / 'scripts/setup_pumita.ps1').read_bytes())
        for record in ('a' * 64 + '  ../escape\n', 'bad record\n',
                       ('a' * 64 + '  absent\n') * 2):
            (kit / 'SHA256SUMS').write_text(record)
            result = subprocess.run(['pwsh', '-NoProfile', '-File', str(script), '-Sdk', str(sdk.parent)],
                                    capture_output=True, text=True, timeout=20)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((kit / '.venv').exists())

    @unittest.skipUnless(shutil.which('pwsh'), 'PowerShell 7 required')
    def test_setup_rejects_duplicate_and_omitted_manifest_entries(self):
        bundle.bundle(self.wheel, self.build, self.out)
        with ZipFile(self.out) as archive:
            archive.extractall(self.root / 'extracted')
        kit = self.root / 'extracted/Pumita'
        sdk = self.root / 'sdk/bin'
        sdk.mkdir(parents=True)
        (sdk / 'amdhip64_7.dll').write_bytes(b'dll')
        manifest = kit / 'SHA256SUMS'
        lines = manifest.read_text().splitlines()
        scenarios = [
            (lines + [lines[0]], 'Duplicate checksum'),
            ([line for line in lines if not line.endswith('  caldera/serve/server.py')], 'Missing checksum'),
            ([line for line in lines if not line.endswith('  caldera/data/profiles/qwen4exp-40x256.prof')],
             'Missing checksum'),
        ]
        for records, error in scenarios:
            with self.subTest(error=error, count=len(records)):
                manifest.write_text('\n'.join(records) + '\n')
                result = subprocess.run(['pwsh', '-NoProfile', '-File', str(kit / 'setup.ps1'),
                                         '-Sdk', str(sdk.parent)], capture_output=True, text=True, timeout=20)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(error, result.stderr)
                self.assertFalse((kit / '.venv').exists())


if __name__ == '__main__':
    unittest.main()
