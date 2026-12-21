"""Static Windows x64 package imports via trusted MSVC DUMPBIN, never LoadLibrary.

The dependency policy is specific to the portable core: a flat application
directory, app-local VC runtime and an external Vulkan loader. It does not
prove that dynamic lookups, exported symbols or driver versions will work.
"""
import argparse
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys


# Explicit baseline. A DLL merely being in the build host's System32 is NOT
# evidence that it is part of Windows or present on a clean target machine.
WINDOWS = set("""
advapi32.dll bcrypt.dll crypt32.dll gdi32.dll kernel32.dll kernelbase.dll
msvcp_win.dll ntdll.dll ole32.dll oleaut32.dll rpcrt4.dll shell32.dll
shlwapi.dll ucrtbase.dll user32.dll version.dll winmm.dll ws2_32.dll
api-ms-win-core-synch-l1-2-0.dll api-ms-win-core-winrt-error-l1-1-0.dll
api-ms-win-core-winrt-l1-1-0.dll api-ms-win-core-winrt-string-l1-1-0.dll
""".split())
WINDOWS.update(f"api-ms-win-crt-{part}-l1-1-0.dll" for part in
               "conio convert environment filesystem heap locale math multibyte private process "
               "runtime stdio string time utility".split())
DRIVER_RUNTIME = {"vulkan-1.dll"}
VC_RUNTIME = set("""
concrt140.dll msvcp140.dll msvcp140_1.dll msvcp140_2.dll msvcp140_atomic_wait.dll
msvcp140_codecvt_ids.dll vccorlib140.dll vcruntime140.dll vcruntime140_1.dll
vcruntime140_threads.dll
""".split())


def find_dumpbin():
    base = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Microsoft Visual Studio"
    for tool in sorted(base.glob("*/*/VC/Tools/MSVC/*/bin/Hostx64/x64/dumpbin.exe"), reverse=True):
        if tool.is_file():
            return tool
    raise ValueError("trusted MSVC dumpbin.exe not found, specify --dumpbin")


def _run_dumpbin(tool, path):
    env = {k: v for k, v in os.environ.items() if k.upper() not in {"LINK", "_LINK_", "PATH"}}
    # Neither the working directory nor PATH should resolve a package tool/DLL.
    env.update(PATH=str(tool.parent), VSLANG="1033")
    result = subprocess.run([str(tool), "/nologo", "/headers", "/dependents", str(path)],
                            cwd=tool.parent, env=env, stdin=subprocess.DEVNULL,
                            capture_output=True, timeout=30, check=False)
    if result.returncode or result.stderr.strip():
        raise ValueError("dumpbin failed")
    return result.stdout.decode("ascii", errors="replace")


def _imports(text, suffix):
    lines = text.splitlines()
    required = {"8664 machine (x64)", "20B magic # (PE32+)", "Summary",
                "File Type: DLL" if suffix == ".dll" else "File Type: EXECUTABLE IMAGE"}
    if not required.issubset({line.strip() for line in lines}) or re.search(r"\bLNK\d{4}\b", text):
        raise ValueError("invalid or unsupported x64 PE listing")
    result = {}
    for key, prefix, label in (("normal", "", ""), ("delay", "Delay ", "delay load ")):
        directory = re.findall(r"(?m)^[ \t]*([0-9A-Fa-f]+) \[ *([0-9A-Fa-f]+)\] RVA \[size\] of "
                               + prefix + r"Import Directory$", "\n".join(lines))
        if len(directory) != 1:
            raise ValueError("ambiguous PE import directory")
        rva, size = (int(value, 16) for value in directory[0])
        title = f"Image has the following {label}dependencies:"
        headings = [i for i, line in enumerate(lines) if line.strip() == title]
        if bool(rva) != bool(size) or len(headings) != int(bool(size)):
            raise ValueError("inconsistent PE import directory")
        names = []
        if headings:
            for line in lines[headings[0]+1:]:
                if not line and not names:
                    continue
                if not line:
                    break
                match = re.fullmatch(r"    ([\w+-][\w.+-]*\.dll)", line, re.ASCII | re.I)
                if not match:
                    raise ValueError("ambiguous or path-qualified DLL import")
                names.append(match[1].lower())
            # The pinned MSVC linker emits one 20-byte normal or 32-byte
            # delay descriptor per DLL plus the terminating null descriptor.
            width = 32 if key == "delay" else 20
            if (len(names)+1)*width != size:
                raise ValueError("unaccounted PE import descriptor")
            if not names or len(set(names)) != len(names):
                raise ValueError("empty or duplicate import descriptors")
        result[key] = sorted(names)
    return result


def _inventory(root):
    for path in sorted(root.iterdir(), key=lambda p: p.name):
        info = path.lstat()
        attributes = getattr(info, "st_file_attributes", 0)
        if stat.S_ISLNK(info.st_mode) or attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError("linked package entry")
        if stat.S_ISDIR(info.st_mode):
            yield from _inventory(path)
        elif stat.S_ISREG(info.st_mode):
            if path.suffix.lower() in {".dll", ".exe"}:
                yield path
            else:
                with path.open("rb") as stream:
                    if stream.read(2) == b"MZ":
                        raise ValueError("unexpected PE extension")
        else:
            raise ValueError("unsupported package entry")


def audit_pe(root, *, dumpbin=None, redist=None):
    """Audit the whole package, including DLLs reached only by delayed imports."""
    files, errors, locations = {}, set(), {}
    external = {"windows": set(), "driver_runtime": set()}
    missing, required_vc, copy_vc = set(), set(), set()
    root = Path(root).resolve()
    tool = Path(dumpbin).resolve() if dumpbin else find_dumpbin().resolve()
    if tool.is_relative_to(root) or not tool.is_file():
        raise ValueError("expected trusted dumpbin outside package")
    if redist is not None:
        redist = Path(redist).resolve()
        if redist.is_relative_to(root) or not redist.is_dir():
            raise ValueError("expected trusted redist directory outside package")
    paths = list(_inventory(root))
    pending = deque((path, path) for path in paths)
    packaged = {path.name.lower() for path in paths}
    if not any(path.suffix.lower() == ".exe" for path in paths):
        errors.add("no application executable")
    while pending:
        path, source = pending.popleft()
        name, relative = path.name.lower(), path.relative_to(root).as_posix()
        if name in locations:
            errors.add(f"ambiguous basename: {name}")
        locations[name] = path.parent
        if name in WINDOWS | DRIVER_RUNTIME or name.startswith(("api-ms-", "ext-ms-")):
            errors.add(f"external component shadowed: {relative}")
        if re.fullmatch(r"(?:msvcp|concrt|vcruntime|vccorlib)\d.*\.dll", name) and name not in VC_RUNTIME:
            errors.add(f"unapproved VC runtime: {relative}")
        try:
            deps = _imports(_run_dumpbin(tool, source), path.suffix.lower())
            with source.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            detail = str(exc) if isinstance(exc, ValueError) else "PE inspection failed"
            errors.add(f"{relative}: {detail}")
            continue
        category = "vc_runtime" if name in VC_RUNTIME else "application"
        files[relative] = dict(category=category, sha256=digest, bytes=source.stat().st_size, **deps)
        # Plan only pinned VC runtime basenames. Never resolve arbitrary missing
        # imports via the developer environment or silently write into the root.
        for library in sorted(VC_RUNTIME.intersection(deps["normal"] + deps["delay"])):
            required_vc.add(library)
            if redist is None or library in packaged or library in copy_vc:
                continue
            candidate = redist / library
            if candidate.is_file() and candidate.resolve() == candidate:
                pending.append((root / "bin" / library, candidate))
                copy_vc.add(library)
    for relative, image in files.items():
        for key in ("normal", "delay"):
            for name in image[key]:
                if name in WINDOWS:
                    external["windows"].add(name)
                elif name in DRIVER_RUNTIME:
                    external["driver_runtime"].add(name)
                elif locations.get(name) != (root / relative).parent:
                    missing.add(name)
                    errors.add(f"{relative}: unresolved {key} import {name}")
    return dict(ok=not errors, files=files, missing=sorted(missing), errors=sorted(errors),
                required_vc_runtime=sorted(required_vc), copy_vc=sorted(copy_vc),
                external={key: sorted(names) for key, names in external.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--dumpbin", type=Path, help="trusted MSVC DUMPBIN executable")
    parser.add_argument("--redist", type=Path, help="plan VC copies from this trusted CRT folder without writing")
    args = parser.parse_args()
    try:
        report = audit_pe(args.root, dumpbin=args.dumpbin, redist=args.redist)
    except (OSError, ValueError) as exc:
        detail = str(exc) if isinstance(exc, ValueError) else "package inventory failed"
        report = dict(ok=False, errors=[detail])
    print(json.dumps(report, indent=2, sort_keys=True))
    return int(not report["ok"])


if __name__ == "__main__":
    sys.exit(main())
