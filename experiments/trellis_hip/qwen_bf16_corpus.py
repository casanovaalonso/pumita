"""Export pinned Qwen4 development windows offline. Each row starts a new context."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
from evaluation.data import DOMAINS, _normalized, _project
from evaluation.manifest import file_digest, write_once


BUILD = ROOT / "build"
OUT = BUILD / "qwen4-bf16-full/corpus"
COMPAT = BUILD / "Qwen4-35B-A3B-BF16/tokenizer-compat/tokenizer.json"
WINDOW = struct.Struct("<256i")
PINS = {
    "ldlq35/largefit/strict/manifest.json": "4b8ca8b18987b934adf0b165798d71cb126027b43d8c353cbdf98128650fd4dd",
    "expanded-data/strict/originals.json": "0808fa985fef83687b530b988bf67a2923b4cfa065347449dcb9df0a59fb4a01",
    "ldlq35/largefit/manifest.json": "33d0074f4d4380cc5b34f25d8c5a37e29a40518822af87a6640425a51177321e",
    "moe35-data/originals.json": "a42f0901b26a8dc1d5610b1d6d33b62e5196c06a3bc4c678dad3e22ef9b3167f",
    "trellis-hip/qwen-three/fresh/ids.bin": "310fc57893d9356ce980b315771e96712ed627e793f243b130696097527cad32",
    "trellis-hip/qwen-three/fresh/manifest.json": "3bd294b14111ef6e208c355f96ff188e92f3ebaf81ab051ea4edda58c17bf1e7",
}
# Pin the exact canonical write_once output, including tokenizer metadata,
# domain order, exclusion claims, source digests and both split descriptors.
EXPORT_MANIFEST_SHA256 = "fccb8115a1a92507c4cb08962dbe8c2886f642132b080803c701e39f0217d7aa"
EXPECTED = {
    "fit": "72baeb4249e7df55d75b34ff83b7a588194a5cecc0431ae67e2e2217a621f90b",
    "eval": "46573d363a73bae44f314eb6ebb3ff2092e2fce0b2e8be244b0197c643b71e84",
}


def pinned(name, build=None):
    data = ((BUILD if build is None else build) / name).read_bytes()
    if sha256(data).hexdigest() != PINS[name]:
        raise ValueError(f"Unexpected source digest for {name}")
    return data


def pack(tokens):
    if len(tokens) != 256 or any(type(t) is not int or not 0 <= t < 248320 for t in tokens):
        raise ValueError("Expected 256 valid Qwen4 token IDs")
    return WINDOW.pack(*tokens)


def spans(window):
    # Each window is independent. A repeated phrase within one document is allowed.
    return {window[i:i+128] for i in range(0, WINDOW.size-128+1, 4)}


class Exclusions:
    def __init__(self):
        self.keys = set()
        self.grams = set()

    def add(self, row, window):
        keys = {("id", _normalized(row["id"])), ("sha256", row["sha256"])}
        if "original_sha256" in row:
            keys.add(("sha256", row["original_sha256"]))
        if "origin" in row:
            keys.add(("origin", _normalized(row["origin"])))
            project = _project(row["origin"])
            if project:
                keys.add(("project", project))
        collisions = self.keys & keys
        if collisions:
            raise ValueError(f"Repeated {sorted(collisions)[0][0]} at {row['id']}")
        grams = spans(window)
        if not self.grams.isdisjoint(grams):
            raise ValueError(f"Shared 32-token span at {row['id']}")
        self.keys.update(keys)
        self.grams.update(grams)


def exclusions(build=None):
    block = Exclusions()
    prior = json.loads(pinned("moe35-data/originals.json", build))["records"]
    for row in prior:
        # Older records have no origin field. Code IDs retain the owner and repository.
        if row["id"].startswith("git:"):
            row["origin"] = row["id"][4:].split("@")[0]
        block.keys.update({("id", _normalized(row["id"])), ("sha256", row["sha256"])})
        if "origin" in row:
            block.keys.add(("project", _project(row["origin"])))
        block.grams.update(spans(pack(row["tokens"])))
    raw = pinned("trellis-hip/qwen-three/fresh/ids.bin", build)
    if struct.unpack_from("<4i", raw) != (248320, 256, 128, 127):
        raise ValueError("Invalid trace token header")
    pool = [WINDOW.pack(*r) for r in WINDOW.iter_unpack(raw[16:])]
    selected = json.loads(pinned("trellis-hip/qwen-three/fresh/manifest.json", build))
    candidates = {sha256(w).hexdigest(): w for w in pool[88:]}
    for window in pool[:88] + [candidates[r["tokens_sha256"]] for r in selected]:
        block.grams.update(spans(window))
    return block


def materialize(name, manifest, texts, block, encode=None):
    payload = bytearray()
    corpus = sha256()
    for i, (row, text) in enumerate(zip(manifest["records"], texts, strict=True)):
        if row["domain"] != DOMAINS[i % len(DOMAINS)] or row["length"] < 256:
            raise ValueError(f"Bad domain order or length at {name}[{i}]")
        if sha256(text).hexdigest() != row["sha256"]:
            raise ValueError(f"Wrong source text at {name}[{i}]")
        corpus.update(text + b"\n")
        window = pack(row["tokens"])
        if encode is not None:
            tokens = encode(text.decode("utf-8"))
            if tokens[:256] != row["tokens"] or len(tokens) != row["length"]:
                raise ValueError(f"Tokenizer mismatch at {name}[{i}]")
        block.add(row, window)
        payload.extend(window)
    if corpus.hexdigest() != manifest["sha256"]:
        raise ValueError(f"Wrong aggregate source digest for {name}")
    return bytes(payload)


def prepare(encode=None, build=None):
    build = BUILD if build is None else build
    fit = json.loads(pinned("ldlq35/largefit/strict/manifest.json", build))
    dev = json.loads(pinned("expanded-data/strict/originals.json", build))
    old = json.loads(pinned("ldlq35/largefit/manifest.json", build))
    earlier = {r["id"]: r for r in old["records"]}
    current = {r["id"]: r for r in fit["records"]}
    removed = sorted(earlier.keys() - current.keys())
    if len(removed) != 4 or any(earlier[i] != current[i] for i in earlier.keys() & current.keys()):
        raise ValueError("Unexpected difference from the original calibration")
    report = dict(model="Qwen4-35B-A3B", dtype="<i4", window_size=256,
                  reset_each_window=True, domain_cycle=list(DOMAINS), source_sha256=PINS,
                  tokenizer=fit["tokenizer"], tokenizer_dll_sha256=dev["dll_sha256"],
                  selection_sha256=dev["selection_sha256"], evaluation="reused development split",
                  previous_fit=dict(removed=removed, added=sorted(current.keys() - earlier.keys())),
                  exclusions=dict(prior_qwen4_windows=236, prior_layer_windows=88+48,
                                  shared_32_token_spans=0, shared_fit_eval_origins=0))
    block = exclusions(build)
    arrays = {}
    docs = build / "expanded-data/strict/docs"
    for name, manifest, texts in (
        ("fit", fit, (build / "ldlq35/largefit/strict/fit.txt").read_bytes().splitlines()),
        ("eval", dev, ((docs / f"{i:04d}.txt").read_bytes() for i in range(2048))),
    ):
        start = len(block.grams)
        data = materialize(name, manifest, texts, block, encode)
        if sha256(data).hexdigest() != EXPECTED[name]:
            raise ValueError(f"Unexpected {name} token payload")
        arrays[name] = data
        report[name] = dict(file=f"{name}.i32", windows=len(data)//WINDOW.size,
                            tokens=len(data)//4, bytes=len(data), sha256=EXPECTED[name],
                            text_sha256=manifest["sha256"], distinct_32grams=len(block.grams)-start,
                            add_special=manifest.get("add_special", False), parse_special=False)
    return arrays, report


def export(out, arrays, report):
    out.mkdir(parents=True, exist_ok=False)
    for name, data in arrays.items():
        path = out / report[name]["file"]
        with path.open("xb") as f:
            f.write(data)
        if file_digest(path) != report[name]["sha256"]:
            raise ValueError(f"Readback failed for {path}")
    return write_once(out / "manifest.json", report)


def verify_export(path):
    """Check identity of the three exported files without reconstructing the sources."""
    root = Path(path)
    manifest = root / "manifest.json"
    raw = manifest.read_bytes()
    actual = sha256(raw).hexdigest()
    if actual != EXPORT_MANIFEST_SHA256:
        raise ValueError(f"{manifest}: expected SHA-256 {EXPORT_MANIFEST_SHA256}, got {actual}")
    report = json.loads(raw)
    for name, windows in (("fit", 1024), ("eval", 2048)):
        payload = root / f"{name}.i32"
        expected_size = windows * WINDOW.size
        size = payload.stat().st_size
        if size != expected_size:
            raise ValueError(f"{payload}: expected {expected_size} bytes, got {size}")
        actual = file_digest(payload)
        if actual != EXPECTED[name]:
            raise ValueError(f"{payload}: expected SHA-256 {EXPECTED[name]}, got {actual}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--source-build", type=Path, help="Historical build directory containing pinned inputs")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify", action="store_true", help="Reconstruct from historical inputs and compare")
    modes.add_argument("--verify-export", action="store_true", help="Check pinned export only, without sources")
    parser.add_argument("--tokenizer", type=Path, help="Require a local tokenizer-compat/tokenizer.json")
    args = parser.parse_args()
    if args.verify_export:
        if args.source_build:
            parser.error("--source-build requires historical reconstruction")
        if args.tokenizer:
            parser.error("--tokenizer requires source texts. Use --verify --tokenizer PATH")
        try:
            verify_export(args.out)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print("Verified export only (no source reconstruction)", args.out, EXPORT_MANIFEST_SHA256)
        return
    if not args.verify and args.out.exists():
        parser.error("Choose a new output directory or use --verify")
    compat = (args.source_build / "Qwen4-35B-A3B-BF16/tokenizer-compat/tokenizer.json"
              if args.source_build is not None else COMPAT)
    encode = None
    if args.tokenizer or compat.exists():
        from tokenizers import Tokenizer
        path = args.tokenizer or compat
        tokenizer = Tokenizer.from_file(str(path))
        print("Checking local tokenizer", file_digest(path))
        encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
    else:
        print("Using pinned token windows. Run --verify --tokenizer PATH when tokenizer-compat is available.")
    arrays, report = prepare(encode, args.source_build)
    if args.verify:
        manifest = args.out / "manifest.json"
        if json.loads(manifest.read_bytes()) != report:
            raise ValueError("Manifest mismatch")
        for name, data in arrays.items():
            if (args.out / report[name]["file"]).read_bytes() != data:
                raise ValueError(f"Changed {name} payload")
        digest = file_digest(manifest)
    else:
        digest = export(args.out, arrays, report)
    print("Verified", args.out, digest)


if __name__ == "__main__":
    main()
