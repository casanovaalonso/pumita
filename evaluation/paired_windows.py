"""Compare development D and E against BF16, optionally including A0.

The caller supplies the two GGUF identities independently of the files.
This measures prediction quality only. It does not audit equal search budgets
or permit a confirmatory claim.
"""
import argparse
from contextlib import contextmanager, ExitStack
from dataclasses import replace
import json
from pathlib import Path
import re

from . import windows as w


@contextmanager
def _hold_candidates(paths):
    """Keep both resolved files readable but deny writing, rename and deletion."""
    import _winapi

    share_read = 0x00000001  # FILE_SHARE_READ only, compatible with llama.cpp's read-only mmap.
    with ExitStack() as handles:
        resolved = {name: path.resolve(strict=True) for name, path in paths.items()}
        for path in resolved.values():
            handle = _winapi.CreateFile(str(path), _winapi.GENERIC_READ, share_read, 0,
                                        _winapi.OPEN_EXISTING, 0, 0)
            handles.callback(_winapi.CloseHandle, handle)
        yield resolved


def run(view, out, *, d, d_sha256, e, e_sha256, include_a0=False, diagnostic=False,
        batch=16, build=w.ROOT/"build", gpu="auto"):
    if type(diagnostic) is not bool or type(include_a0) is not bool:
        raise ValueError("expected boolean development options")
    paths = {"d": Path(d), "e": Path(e)}
    pins = {"d": d_sha256, "e": e_sha256}
    for name, pin in pins.items():
        if not isinstance(pin, str) or not re.fullmatch("[0-9a-f]{64}", pin):
            raise ValueError(f"expected external SHA-256 for {name}")
    data, selected = w._prepare(view, out, diagnostic, batch)
    arms = [("bf16", "bf16", 34), ("d", "d", 37), ("e", "e", 37)]
    if include_a0:
        arms.append(("a0", "a0", 37))
    pairs = [("bf16", name) for name, _, _ in arms[1:]]
    study = dict(split="dev", confirmatory=False, budget_equality="not_assessed",
                 candidate_pins=pins, identical_candidates=d_sha256 == e_sha256,
                 include_a0=include_a0, documents=len(selected),
                 layers={name: layers for name, _, layers in arms})
    with _hold_candidates(paths) as locked:
        for name, path in locked.items():
            w._verify(path, pins[name])
        reader = w._reader(build, gpu, include_a0=include_a0)
        for name, path in locked.items():
            if w._vocabulary(path) != (reader.size, reader.vocab_sha):
                raise ValueError(f"untrusted vocabulary for {name}")
        # Reader.verify checks the external pins again before publishing scores.
        reader = replace(reader, files=reader.files | locked, hashes=reader.hashes | pins)
        return w._measure(out, data, selected, reader, diagnostic, batch, arms, pairs, study=study)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    for name in ("d", "e"):
        parser.add_argument(f"--{name}", type=Path, required=True, metavar="GGUF")
        parser.add_argument(f"--{name}-sha256", required=True, metavar="SHA256")
    parser.add_argument("--include-a0", action="store_true")
    parser.add_argument("--diagnostic", action="store_true", help="First dev window per domain (4 total)")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--build", type=Path, default=w.ROOT/"build")
    parser.add_argument("--gpu", default="auto")
    scores = run(**vars(parser.parse_args()))
    print(json.dumps({"study": scores["study"], "pairs": scores["pairs"]}, allow_nan=False))
