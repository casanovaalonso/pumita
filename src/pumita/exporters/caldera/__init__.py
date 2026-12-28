"""Export raw Pumita MoE matrices through the companion Caldera converter."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from ...core import ROLES
from ...pipeline import verify_export
from ...storage import digest


def check_architecture(manifest):
    if not isinstance(manifest, dict) or not isinstance(manifest.get("spec"), dict):
        raise ValueError("Invalid MoE manifest or model specification")
    if tuple(manifest["spec"].get("roles", ROLES)) != ROLES:
        raise ValueError("Caldera export requires Qwen4 gate/up/down experts")


def export(source: Path, output: Path, *, caldera: Path, base: Path, table: Path,
           experimental=False) -> Path:
    """Produce a new .basalt pack without changing inputs or running a device.

    ``source`` is a pumita-moe-v1 directory. ``caldera`` is the companion
    checkout containing tools/convert/pumita_moe.py. ``base`` is a Qwen4
    .basalt pack supplying the same dense tensors, router order and tokenizer;
    ``table`` is the pinned 4096-level FP32LE circular H64 codebook.
    Caldera validates its supported geometry, projection tiers, scales and
    hashes, then writes and publishes the pack atomically.
    """
    source, output, caldera, base, table = map(Path, (source, output, caldera, base, table))
    converter = caldera / "tools" / "convert" / "pumita_moe.py"
    for path in (source / "manifest.json", converter, base, table):
        if not path.is_file():
            raise FileNotFoundError(path)
    if output.exists():
        raise FileExistsError(output)
    if not experimental:
        manifest = verify_export(source, publishable=True)
        check_architecture(manifest)
        if digest(table) != manifest["table_sha256"]:
            raise ValueError("Export table disagrees with quantized artifact")
    output.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [
            sys.executable,
            str(converter.resolve()),
            *([] if experimental else ["--publishable"]),
            "--source",
            str(source.resolve()),
            "--out",
            str(output.resolve()),
            "--base",
            str(base.resolve()),
            "--table",
            str(table.resolve()),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        raise ValueError(f"Caldera export failed: {detail or f'exit {result.returncode}'}")
    if not output.is_file():
        raise RuntimeError("Caldera converter returned success without an output pack")
    return output


__all__ = ["export"]
