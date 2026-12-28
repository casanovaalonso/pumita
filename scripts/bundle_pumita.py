"""Combine a verified wheel and Caldera archive into a local Windows kit."""

import argparse
import base64
import csv
import hashlib
import io
import os
import re
import stat
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
import pumita_docs  # noqa: E402

from pumita.storage import read  # noqa: E402

LAUNCHER = b'''@echo off\r\nsetlocal\r\nif not defined PUMITA_HOME set "PUMITA_HOME=%~dp0.pumita"\r\nset "PUMITA_CALDERA=%~dp0caldera"\r\nset "PYTHONDONTWRITEBYTECODE=1"\r\nset "PYTHONPYCACHEPREFIX=%~dp0.pumita\\pycache"\r\nif not exist "%~dp0.pumita-sdk" (echo Run setup.ps1 first. 1>&2 & exit /b 1)\r\nset "HIP_PATH="\r\nset /p HIP_PATH=<"%~dp0.pumita-sdk"\r\nif not defined HIP_PATH (echo Run setup.ps1 first. 1>&2 & exit /b 1)\r\n"%~dp0.venv\\Scripts\\pumita.exe" %*\r\nexit /b %errorlevel%\r\n'''


def members(archive):
    """Reject unsafe or ambiguous paths on a Windows extraction target."""
    found = {}
    for item in archive.infolist():
        name = item.filename
        parts = name.rstrip('/').split('/')
        if (not name or name.startswith('/') or '\\' in name or ':' in name
                or any(not p or p in ('.', '..') or p.endswith(('.', ' '))
                       or re.search(r'[<>"|?*\x00-\x1f]', p)
                       or re.fullmatch(r'(?i:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?', p)
                       for p in parts)
                or stat.S_ISLNK(item.external_attr >> 16)):
            raise ValueError(f"Unsafe ZIP path: {name!r}")
        key = name.rstrip('/').casefold()
        if key in found:
            raise ValueError(f"Duplicate ZIP path: {name}")
        found[key] = item
    for key, item in found.items():
        segments = key.split('/')
        for i in range(1, len(segments)):
            parent = found.get('/'.join(segments[:i]))
            if parent is not None and not parent.is_dir():
                raise ValueError(f"ZIP file shadows directory: {item.filename}")
    return found


def validate_wheel(path):
    with ZipFile(path) as wheel:
        entries = members(wheel)
        files = {item.filename: item for item in entries.values() if not item.is_dir()}
        records = [name for name in files if re.fullmatch(r'[^/]+\.dist-info/RECORD', name)]
        if len(records) != 1 or 'pumita/__init__.py' not in files:
            raise ValueError('Wheel missing package or unique RECORD')
        record = records[0]
        prefix = record.rsplit('/', 1)[0]
        if not prefix.lower().startswith('pumita-') or any(prefix + '/' + n not in files for n in ('METADATA', 'WHEEL')):
            raise ValueError('Wheel missing Pumita metadata')
        rows = list(csv.reader(io.StringIO(wheel.read(record).decode('utf-8'), newline='')))
        seen = set()
        for row in rows:
            if len(row) != 3 or row[0] in seen or row[0] not in files:
                raise ValueError('Invalid or duplicate wheel RECORD entry')
            name, digest, size = row
            seen.add(name)
            if name == record:
                if digest or size:
                    raise ValueError('RECORD must not hash itself')
                continue
            data = wheel.read(name)
            actual = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode('ascii')
            if digest != 'sha256=' + actual or size != str(len(data)):
                raise ValueError(f'Wheel RECORD mismatch: {name}')
        if seen != set(files):
            raise ValueError('Wheel RECORD omits files')
        table = 'pumita/levels/levels.f32le'
        if table not in files:
            raise ValueError('Wheel is missing its H64 table')
        return hashlib.sha256(wheel.read(table)).hexdigest()


def validate_runtime(archive):
    entries = members(archive)
    files = [item for item in entries.values() if not item.is_dir()]
    roots = {item.filename.split('/')[0] for item in files}
    if len(roots) != 1 or not files or any('/' not in item.filename for item in files):
        raise ValueError('Caldera ZIP must have one root directory')
    root = roots.pop()
    required = ('bin/basalt.exe', 'serve/server.py', 'data/profiles/qwen4exp-40x256.prof')
    for path in required:
        item = entries.get((root + '/' + path).casefold())
        if item is None or item.is_dir() or item.file_size == 0:
            raise ValueError(f'Caldera ZIP is missing required runtime files: {path}')
    return root, files


def locked_wheels(directory, lock):
    """Include exactly the Windows wheels whose bytes and names match the lock."""
    expected = {}
    for line in lock.decode('utf-8').splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        match = re.fullmatch(r'([\w.-]+)==(\S+) +--hash=sha256:([a-f0-9]{64})', line)
        if not match or match[3] in expected:
            raise ValueError('Expected unique, pinned wheel hashes')
        expected[match[3]] = match[1].lower().replace('-', '_') + '-' + match[2] + '-'
    if not expected:
        raise ValueError('Empty dependency lock')
    for path in sorted(directory.glob('*.whl')):
        data = path.read_bytes()
        prefix = expected.pop(hashlib.sha256(data).hexdigest(), None)
        if prefix is None or not path.name.lower().startswith(prefix):
            raise ValueError(f'Unexpected dependency wheel: {path.name}')
        yield path.name, data
    if expected:
        raise ValueError(f'Missing dependency wheels: {sorted(expected.values())}')


def bundle(wheel, build, output, wheelhouse=None):
    packages = list((build / 'dist').glob('basalt-*-windows-x64-h64.zip'))
    if len(packages) != 1 or not wheel.name.startswith('pumita-') or wheel.suffix != '.whl':
        raise ValueError('Expected one H64 archive and a Pumita wheel')
    if output.exists():
        raise FileExistsError(output)
    wheel_table = validate_wheel(wheel)
    report = read(build / 'pumita-native.json')
    if not isinstance(report, dict) or report.get('schema') != 'pumita-native-build-v1':
        raise ValueError('Missing or invalid native build report')
    declared = report.get('files')
    if not isinstance(declared, dict):
        raise ValueError('Native build report is missing artifact hashes')
    for name in ('trellis_tiled.dll', 'qwen_mixed_probe.dll', 'levels.f32le'):
        path = build / 'encoders' / name
        data = path.read_bytes()
        if not data or declared.get(name) != hashlib.sha256(data).hexdigest():
            raise ValueError(f'Native build hash mismatch: {name}')
    if wheel_table != declared['levels.f32le']:
        raise ValueError('Different H64 tables in the wheel and native build')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, suffix='.partial', delete=False) as stream:
            temporary = Path(stream.name)
        checks = []
        with ZipFile(temporary, 'w', ZIP_DEFLATED) as out, ZipFile(packages[0]) as runtime:
            root, runtime_files = validate_runtime(runtime)
            written = set()

            def add(name, data):
                key = name.casefold()
                if key in written:
                    raise ValueError(f'Duplicate output path: {name}')
                written.add(key)
                out.writestr('Pumita/' + name, data)
                checks.append(f'{hashlib.sha256(data).hexdigest()}  {name}')

            add(wheel.name, wheel.read_bytes())
            chat_lock = (ROOT / 'requirements/pumita-chat-win.lock').read_bytes()
            add('pumita-chat-win.lock', chat_lock)
            add('h64-cpu-win.lock', (ROOT / 'requirements/h64-cpu-win.lock').read_bytes())
            if wheelhouse is not None:
                for name, data in locked_wheels(wheelhouse, chat_lock):
                    add('dependencies/' + name, data)
            add('setup.ps1', (ROOT / 'scripts/setup_pumita.ps1').read_bytes())
            for name, data in pumita_docs.kit_guides():
                add(name, data)
            notices = 'THIRD_PARTY_NOTICES.md'
            add(notices, pumita_docs.offline_reference(notices, (ROOT / notices).read_bytes(), set()))
            add('pumita.cmd', LAUNCHER)
            for name in ('trellis_tiled.dll', 'qwen_mixed_probe.dll'):
                data = (build / 'encoders' / name).read_bytes()
                if not data or hashlib.sha256(data).hexdigest() != declared[name]:
                    raise ValueError(f'Native build hash mismatch: {name}')
                add('encoders/' + name, data)
            paths = {'caldera/' + item.filename[len(root) + 1:]: item for item in runtime_files}
            for name, item in paths.items():
                data = runtime.read(item)
                if name.endswith('.md'):
                    data = pumita_docs.offline_reference(name, data, paths)
                add(name, data)
            out.writestr('Pumita/SHA256SUMS', '\n'.join(checks) + '\n')
        with ZipFile(temporary) as archive:
            members(archive)
            pumita_docs.check_zip(archive)
            if archive.testzip() is not None:
                raise ValueError('Invalid bundle')
        os.link(temporary, output)  # Atomic, and never replace a concurrent output.
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wheel', type=Path, required=True)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--wheelhouse', type=Path, help='Embed the exact locked Python dependencies for offline setup')
    args = parser.parse_args()
    try:
        bundle(args.wheel, args.build, args.out, args.wheelhouse)
    except (OSError, ValueError, BadZipFile) as exc:
        parser.error(str(exc))
    print(args.out)


if __name__ == '__main__':
    main()
