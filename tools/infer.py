import argparse
import codecs
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODEL_METADATA = ('tekken.json', 'params.json', 'consolidated.safetensors.index.json')


def verify_overlay_checkpoint(model):
    results = ROOT / 'results'
    metadata = json.loads((results / 'scale/capture.json').read_bytes())['provenance']['files']
    shards = json.loads((results / 'domain/model_sha256.json').read_bytes())
    # Check metadata first to avoid reading large shards for an incompatible model.
    expected = {name: metadata[name] for name in MODEL_METADATA}
    expected.update(shards)
    for name, digest in expected.items():
        path = model / name
        with path.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != digest:
            raise ValueError(f'Checkpoint SHA-256 mismatch for {path}')


def main():
    p = argparse.ArgumentParser(description='Vulkan text inference')
    p.add_argument('--model', type=Path, default=Path.home() / 'Documents/models/NemoChonk-Nano-95B-A7B-Preview')
    p.add_argument('--gpu', default='AMD Radeon RX 9070 XT')
    p.add_argument('--context', type=int, default=8192)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--ids')
    source.add_argument('--prompt')
    p.add_argument('--chat', action='store_true')
    p.add_argument('--max-tokens', type=int)
    rates = p.add_mutually_exclusive_group()
    rates.add_argument('--ldlq28',type=Path,help='Verified Trellis 4096 + LDLQ run directory')
    rates.add_argument('--h64-28',action='store_true',help='Require all 28 direct H64 expert banks')
    rates.add_argument('--h64-english',action='store_true',help='Load the English mixed calibration, 28 banks')
    rates.add_argument('--h64-scale',type=int,choices=(4,16,64))
    p.add_argument('--h64-steps',type=int,choices=(4,16),default=4)
    rates.add_argument('--amd-q2',action='store_true',help='Direct MXFP4 to Q2 pilot on layer 5, original elsewhere')
    rates.add_argument('--amd-q2-h64',action='store_true',help='Direct Q2 pilot with signed Hadamard rotation on layer 5')
    rates.add_argument('--rtr', action='store_true', help='Legacy hybrid mode, layers 5 and 7 only')
    rates.add_argument('--rtr28', dest='rtr', action='store_const', const='all',
                       help='Require all 28 routed expert banks from the pinned 32 GB manifest')
    p.add_argument('--mxfp8', action='store_true', help='Experimental FP8 rounding of projections and MXFP4 inputs')
    p.add_argument('--debug', action='store_true')
    p.add_argument('--dump', type=Path)
    p.add_argument('--temperature', type=float, default=0.0)
    p.add_argument('--top-p', type=float, default=1.0)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    if args.h64_steps!=4 and not args.h64_scale:
        p.error('--h64-steps requires --h64-scale')
    if (args.ldlq28 or args.amd_q2 or args.amd_q2_h64 or args.h64_28 or args.h64_english or args.h64_scale) and args.mxfp8:
        p.error('--amd-q2 requires FP32 activations')
    if args.max_tokens is None:
        args.max_tokens = 128 if args.chat else 16
    if not 1 <= args.context <= 8192 or args.max_tokens < 1:
        p.error('--context must be 1..8192 and --max-tokens must be positive')
    if not np.isfinite(args.temperature) or args.temperature < 0 or not 0 < args.top_p <= 1:
        p.error('--temperature must be nonnegative and --top-p must be in (0, 1]')
    if args.chat and args.prompt is None:
        p.error('--chat requires --prompt')
    if any((args.ldlq28, args.h64_28, args.h64_english, args.h64_scale,
            args.amd_q2, args.amd_q2_h64, args.rtr)):
        print('Verifying overlay checkpoint metadata and full weight shards.', file=sys.stderr, flush=True)
        try:
            verify_overlay_checkpoint(args.model)
        except (OSError, ValueError, KeyError) as exc:
            p.error(f'Cannot verify --model for expert overlays: {exc}')
    if args.mxfp8:
        print('Experimental MXFP8 mode exceeds the FP32 parity threshold.', file=sys.stderr)
    from vendor.lamq.tokenizer import Tekken
    from vk_engine import Engine
    tok = Tekken(args.model)
    try:
        ids = [int(x) for x in args.ids.split(',')] if args.ids is not None else (tok.chat(args.prompt) if args.chat else tok.encode(args.prompt, add_special_tokens=True))
    except ValueError as exc:
        p.error(str(exc))
    if not ids or any(i < 0 or i >= 262144 for i in ids):
        p.error('IDs must be nonempty and in 0..262143')
    if len(ids) + args.max_tokens - 1 > args.context:
        p.error('prompt and generation exceed context capacity')
    rng = np.random.default_rng(args.seed)
    started = time.perf_counter()
    if args.ldlq28:
        from ldlq_runtime import LDLQEngine
        decoder = LDLQEngine(args.model,args.gpu,args.context,directory=args.ldlq28,debug=args.debug)
    else:
        decoder = Engine(args.model, args.gpu, args.context, args.rtr, args.debug, args.mxfp8)
    with decoder as engine:
        if args.h64_28:
            engine.use_h64()
        if args.h64_english:
            from capture28 import ENGLISH
            engine.use_h64(ENGLISH)
        if args.h64_scale:
            from capture28 import ROOT
            folder=ROOT/'build/scale'/f'x{args.h64_scale}'
            engine.use_h64(folder if args.h64_steps==4 else folder/'steps16')
        if args.amd_q2 or args.amd_q2_h64:
            engine.use_q2_layer5(args.amd_q2_h64)
        load = time.perf_counter() - started
        print(f'Q2 {len(engine.q2_layers)}/28 | RTR {len(engine.overlay)-len(engine.q2_layers)}/28 | MXFP4 {28-len(engine.overlay)}/28 | BF16 backbone',file=sys.stderr)
        started = time.perf_counter()
        for i, token in enumerate(ids):
            logits = engine.step(token, dump=args.dump, head=i == len(ids) - 1)
        prefill = time.perf_counter() - started
        decoder = codecs.getincrementaldecoder('utf-8')('replace')
        thinking = False
        decode_time = 0.0
        steps = 0
        for i in range(args.max_tokens):
            if args.temperature == 0:
                token = int(np.argmax(logits))
            else:
                scores = np.asarray(logits, dtype=np.float64)
                scores -= scores.max()
                scores /= args.temperature
                probs = np.exp(scores)
                probs /= probs.sum()
                order = np.argsort(probs)[::-1]
                cut = np.searchsorted(np.cumsum(probs[order]), args.top_p) + 1
                order = order[:cut]
                weights = probs[order] / probs[order].sum()
                token = int(rng.choice(order, p=weights))
            if token == tok.eos:
                break
            if args.chat and token in (tok.begin, tok.end):
                thinking = token == tok.begin
            elif not thinking:
                print(decoder.decode(tok.chunk(token)), end='', flush=True)
            if i + 1 < args.max_tokens:
                started = time.perf_counter()
                logits = engine.step(token, dump=args.dump)
                steps += 1
                decode_time += time.perf_counter() - started
        print(decoder.decode(b'', final=True), flush=True)
        if thinking:
            print('Generation ended during reasoning. Increase --max-tokens.', file=sys.stderr)
        speed = f'{steps / decode_time:.2f} tokens/s' if steps else 'n/a'
        print(f'load {load:.2f}s | prefill {len(ids)} tokens at {len(ids) / prefill:.2f} tokens/s | '
              f'decode {steps} steps at {speed}', file=sys.stderr)


if __name__ == '__main__':
    main()
