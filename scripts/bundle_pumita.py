"""Combine an installed-wheel candidate and validated native build into a local Windows kit."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    packages = list((args.build / "dist").glob("basalt-*-windows-x64-h64.zip"))
    if len(packages) != 1 or not args.wheel.name.startswith("pumita-"):
        parser.error("Expected one H64 archive and a Pumita wheel")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    checks = []

    def add(name, data):
        if name.startswith("/") or "\\" in name or ":" in name or ".." in name.split("/"):
            raise ValueError(f"Unsafe archive path {name}")
        out.writestr("Pumita/" + name, data)
        checks.append(f"{hashlib.sha256(data).hexdigest()}  {name}")

    with ZipFile(args.out, "x", ZIP_DEFLATED) as out, ZipFile(packages[0]) as runtime:
        add(args.wheel.name, args.wheel.read_bytes())
        for lock in ("pumita-chat-win.lock", "h64-cpu-win.lock"):
            add(lock, (ROOT / "requirements" / lock).read_bytes())
        add("setup.ps1", (ROOT / "scripts/setup_pumita.ps1").read_bytes())
        add("START.md", (ROOT / "docs/pumita-windows.md").read_bytes())
        add("THIRD_PARTY_NOTICES.md", (ROOT / "THIRD_PARTY_NOTICES.md").read_bytes())
        add("pumita.cmd", b'@echo off\r\n"%~dp0.venv\\Scripts\\pumita.exe" %*\r\n')
        for name in ("trellis_tiled.dll", "qwen_mixed_probe.dll"):
            add("encoders/" + name, (args.build / "encoders" / name).read_bytes())
        for member in runtime.namelist():
            if not member.endswith("/"):
                add("caldera/" + member.split("/", 1)[1], runtime.read(member))
        out.writestr("Pumita/SHA256SUMS", "\n".join(checks) + "\n")
    with ZipFile(args.out) as archive:
        if archive.testzip() is not None:
            raise ValueError("Invalid bundle")
    print(args.out)


if __name__ == "__main__":
    main()
