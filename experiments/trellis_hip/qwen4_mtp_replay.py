"""Check Qwen4 plain, MTP or DFlash2 against the five plain greedy references."""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path

from qwen4_live import EOS, FIXTURE, panel
from qwen_spec_abba import run
from serve_qwen_h64 import CONTROL, D275, DIGESTS, MODEL, evaluation_environment, verify_digest

ROOT = Path(__file__).resolve().parents[2]
REBUILT = {
    "uniform": "496135d9dde2ac065ca28f6be433a767fc6721ef8f6fde02d54b2e993a9e7bbf",
    "d275": "824b1df765aba14693e58b6e9163131bf7d93abdc9f2751703ec167aa69b18db",
}
BANKS = {
    "h64": "08bbd3ee09fe621960108dd72bb350dc0f0f41500df561d7a7de169e6713d4b7",
    "cal": "e856dc9859e2451f9de97774ed0f602357e7feac27e2094c5094b992d2345e7e",
    "q4": "d1f1168998526bee510f62d1135b3f9e1d7e7dab5e9a913702c264b1a99458b4",
}
BANK_ENV = "BASALT_QWEN4_MTP_BANK"


def fit_prompts(path):
    import struct
    from qwen_bf16_encode import FIT_SHA256

    verify_digest(path, FIT_SHA256)
    data = path.read_bytes()
    for i in range(48):
        tokens = struct.unpack_from("<128i", data, (i * 17 + 2) * 256 * 4)
        if min(tokens) < 0 or max(tokens) >= 248320:
            raise ValueError("Invalid fit token")
        yield f"fit{i}", 192, tokens


def draft_flags(mode, out):
    spec = {"plain": 0, "dflash2": 8}.get(mode, 4)
    flags = ["--spec", str(spec), "--suffix-draft", "0"]
    if spec:
        flags.extend(["--drafter", "dflash2"] if mode == "dflash2"
                     else ["--drafter", "mtp", "--mtp-max-t", "4"])
        flags.extend(["--draft-log", str(out.resolve() / "windows.log")])
    return spec, flags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", choices=REBUILT, required=True)
    parser.add_argument("--rebuilt", action="store_true", help="Use the official MTP rebuild")
    parser.add_argument("--mode", choices=["plain", "dflash2", "q2", *BANKS], default="q2")
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--bank-sha256", help="Explicit hash for an independently encoded bank")
    for key in ("engine", "model", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--engine-sha256", required=True)
    parser.add_argument("--fit", type=Path, help="Calibration only, requires the trace build and fit.i32")
    args = parser.parse_args()
    if args.mode in BANKS:
        if not args.rebuilt or not args.bank:
            parser.error("External banks need --rebuilt and --bank")
    elif args.bank or args.bank_sha256:
        parser.error("Plain, DFlash2 and Q2 runs take no external bank")
    if args.fit and (args.pack != "uniform" or args.mode != "h64" or args.bank_sha256):
        parser.error("Fit requires the rebuilt uniform pack and the original H64 bank")
    engine = args.engine.resolve(strict=True)
    model = args.model.resolve(strict=True)
    profile = engine.parents[1] / "data/profiles/qwen4exp-40x256.prof"
    pack = D275 if args.pack == D275 else MODEL
    ref = json.loads((ROOT / "results/qwen4-caldera" / f"live-{args.pack}.json").read_text())
    if hashlib.sha256(FIXTURE.read_text().encode()).hexdigest() != ref["prompts_sha256"]:
        raise ValueError("Unexpected prompt fixture")
    expected = REBUILT[args.pack] if args.rebuilt else DIGESTS[pack]
    verify_digest(engine, args.engine_sha256.lower())
    verify_digest(profile, DIGESTS[CONTROL])
    verify_digest(model, expected)
    env = evaluation_environment(engine)
    env.pop(BANK_ENV, None)
    env.pop("BASALT_QWEN4_MTP_TRACE", None)
    if args.fit:
        env["BASALT_QWEN4_MTP_TRACE"] = str(args.out.resolve() / "fit.rows")
    bank_sha = None
    if args.bank:
        bank_sha = args.bank_sha256 or BANKS[args.mode]
        verify_digest(args.bank, bank_sha)
        env[BANK_ENV] = str(args.bank.resolve(strict=True))
    spec, draft = draft_flags(args.mode, args.out)
    flags = ["--max-context", "1024", "--prefill", "256", "--prompt-cache", "0",
             "--ple-io", "direct", "--eos-ids", EOS, *draft]
    quant = "Trellis-H64-Mixed-Down" if pack == D275 else "Trellis-H64-2.25"
    cmd = [str(engine), "--serve", "--model", str(model), "--gpu", "0",
           "--expert-profile", str(profile), *flags]
    prompts = list(fit_prompts(args.fit)) if args.fit else None
    result = run(args.out, cmd, env, quant, spec, evaluate=partial(panel, lookup=0, prompts=prompts))
    log = (args.out / "server.err").read_text(errors="replace")
    if args.fit:
        trace = args.out / "fit.rows"
        if not trace.stat().st_size or trace.stat().st_size % 8240 or "external H64 expert bank" not in log:
            raise ValueError("Missing or incomplete MTP calibration")
        print(trace, hashlib.sha256(trace.read_bytes()).hexdigest())
        return
    matches = [x["sha256"] == y["sha256"] for x, y in
               zip(result["measured"], ref["runs"][0]["measured"], strict=True)]
    result.update(model_sha256=expected, engine_sha256=args.engine_sha256.lower(),
                  bank_sha256=bank_sha, mode=args.mode, matches=matches)
    (args.out / "result.json").write_text(json.dumps(result, indent=2))
    if args.bank and ("external " + ("Q4" if args.mode == "q4" else "H64") + " expert bank") not in log:
        raise ValueError("External bank not confirmed by the engine")
    if not all(matches):
        raise ValueError("Output mismatch. Keep the saved run for diagnosis.")
    print(args.pack, args.mode, round(result["stream_tps"], 2), "tok/s",
          [sum(r[key] for r in result["measured"]) for key in ("accepted", "offered", "windows")])


if __name__ == "__main__":
    main()
