"""Run the pinned Pumita reader on the Ember base RCO export."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MODEL = "Ember-2B-LDLQ-rco.safetensors"
FILES = {
    MODEL: "27b4342707fbfbbfd7cec037ee4da0dff53c750fc454429df2400abe4c9842ce",
    "tokenizer.json": "c3622d1829a9e355349d27915a274718b55a5f997e0bb6009c6a472b51ff2eff",
    "config.json": "b3077ed99e1eeede1821c990f777d17b1410e86322d1a4554fd39534ebe83b39",
    "base-index.json": "9fba41964a207ca60d7da808edb02632294580ba38cf4d77e4f2ae89af587af5",
}
# Keep the original cache directory so offline installations remain usable.
SOURCES = {
    "quantizame-esta": ("casanovaalonso/pumita", "da61f9b6215f330a75354fd3cbc5a6c59586f36a",
                        ["tests/reference", "tools", "evaluation", "scripts", "results/trellis-amd"]),
    "ember": ("Zihao-Wu06/Ember-2B-base", "0a490ae4a41762ec437693d39aed460c231e6a61",
              ["runs/mac_eval", "moe_llm", "data/tokenizer"]),
    "llama.cpp": ("casanovaalonso/llama.cpp", "3b72f5d9390999bf31b2484505f71a2c08d704c5", ["gguf-py"]),
}


def verify(path, expected):
    if not path.is_file():
        raise SystemExit(f"Missing {path}. Download the entire model repository.")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise SystemExit(f"Wrong SHA-256 for {path}")


def sources(cache, prepare):
    for name, (repo, rev, folders) in SOURCES.items():
        dest = cache / name
        git = ["git", "-C", str(dest)]
        if not dest.exists() and prepare:
            print(f"Preparing {repo} at {rev}", flush=True)
            dest.mkdir(parents=True)
            for args in (["init", "-q"], ["config", "core.autocrlf", "false"],
                         ["remote", "add", "origin", f"https://github.com/{repo}.git"],
                         ["sparse-checkout", "set", *folders],
                         ["fetch", "--depth=1", "--filter=blob:none", "origin", rev],
                         ["checkout", "--detach", "FETCH_HEAD"]):
                subprocess.run(git + args, check=True)
        if not (dest / ".git").is_dir():
            raise SystemExit(f"Missing {dest}. Run with --prepare once.")
        head = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
        if head != rev or subprocess.check_output(git + ["status", "--porcelain"]):
            raise SystemExit(f"Expected clean {repo} revision {rev}. Use a fresh --cache.")
    # Only the level table from the reader patch is needed. Leave Git checkouts clean.
    table = cache / "llama.cpp/ggml/src/trellis2-table.inc"
    if not table.exists() and prepare:
        patch = cache / "quantizame-esta/results/trellis-amd/trellis2-decode.patch"
        subprocess.run(["git", "-C", str(cache / "llama.cpp"), "apply", "--include=ggml/src/trellis2-table.inc",
                        str(patch)], check=True)
        with (cache / "llama.cpp/.git/info/exclude").open("a") as f:
            f.write("\n/ggml/src/trellis2-table.inc\n")
    if not table.exists():
        raise SystemExit("Missing Trellis table. Use --prepare.")
    if prepare:
        # Materialize any Git attributes needed for subsequent offline status checks.
        subprocess.run(["git", "-C", str(cache / "llama.cpp"), "status", "--porcelain"], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="Fetch the three pinned Git dependencies")
    parser.add_argument("--cache", type=Path, default=Path(".ember-runtime"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--prompt", default="def fibonacci(n):\n")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    cache = args.cache.resolve()
    for name, digest in FILES.items():
        verify(ROOT / name, digest)
    sources(cache, args.prepare)
    for name, alias in [("config.json","config.json"), ("base-index.json","model.safetensors.index.json")]:
        if not (cache / alias).exists() and args.prepare:
            shutil.copyfile(ROOT / name, cache / alias)
        verify(cache / alias, FILES[name])
    quant = cache / "quantizame-esta"
    sys.path[:0] = [str(quant), str(quant / "tests/reference"), str(quant / "tools")]
    os.environ["QWEN_LLAMA_SOURCE"] = str(cache / "llama.cpp")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    sys.dont_write_bytecode = True
    from tokenizers import Tokenizer
    import ember_eval
    from ember_packed import read_model
    torch = ember_eval.torch
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("GPU unavailable in this PyTorch installation. Use --device cpu.")
    ember_eval.ROOT, ember_eval.SOURCE = cache, cache / "ember"
    print("Decoding Ember weights into FP32...", flush=True)
    model = read_model(ROOT / MODEL).to(args.device).eval()
    if args.device == "cpu":
        # Upstream's CPU policy skips experts that did not receive any tokens.
        for layer in model.blocks[1:]:
            layer.ffn.impl = "loop"
    print(f"Generating on {args.device}...", flush=True)
    import mac_lm
    import decode
    tokenizer = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    with torch.inference_mode():
        ids = decode.generate_ids(model, mac_lm.encode(tokenizer, args.prompt), max_new=args.max_new_tokens)
    print(args.prompt + tokenizer.decode(ids))


if __name__ == "__main__":
    main()
