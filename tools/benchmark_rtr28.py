import argparse
import codecs
import json
import time
from pathlib import Path

import numpy as np

PROMPTS = ['La capital de Francia es', 'El sistema solar está formado por']


def run_case(Engine, tok, model, gpu, prompt, mode, max_tokens):
    ids = tok.encode(prompt, add_special_tokens=True)
    if not ids or len(ids) + max_tokens - 1 > 8192:
        raise ValueError('Prompt and generation exceed context capacity')
    started = time.perf_counter()
    with Engine(model, gpu, 8192, rtr='all' if mode == 'rtr28' else False) as engine:
        load = time.perf_counter() - started
        layers = len(engine.overlay)
        if layers != (28 if mode == 'rtr28' else 0):
            raise AssertionError(f'Wrong RTR coverage for {mode}: {layers}')
        traffic = sum(entry[1]*4*10 for entry in engine.overlay.values()) + (28-layers)*33423360
        started = time.perf_counter()
        for i, token in enumerate(ids):
            logits = engine.step(token, head=i == len(ids) - 1)
        prefill = time.perf_counter() - started
        generated, timings = [], []
        eos = False
        for i in range(max_tokens):
            token = int(np.argmax(logits))
            if token == tok.eos:
                eos = True
                break
            generated.append(token)
            if i + 1 < max_tokens:
                started = time.perf_counter()
                logits = engine.step(token)
                timings.append(time.perf_counter() - started)
        decoder = codecs.getincrementaldecoder('utf-8')('replace')
        decoded = ''.join(decoder.decode(tok.chunk(token)) for token in generated)
        decoded += decoder.decode(b'', final=True)
    total = sum(timings)
    return dict(prompt=prompt, prompt_ids=list(ids), mode=mode, rtr_layers=layers,
                expert_bytes_per_step=traffic,
                load_seconds=load, prefill_seconds=prefill, generated_ids=generated,
                text=decoded, stopped_on_eos=eos, decode_step_seconds=timings,
                decode_steps=len(timings), decode_seconds=total,
                decode_tokens_per_second=len(timings) / total if total else None)


def main():
    p = argparse.ArgumentParser(description='Compare greedy Vulkan decode throughput with 28 RTR layers')
    p.add_argument('--model', type=Path, default=Path.home() / 'Documents/models/NemoChonk-Nano-95B-A7B-Preview')
    p.add_argument('--gpu', default='AMD Radeon RX 9070 XT')
    p.add_argument('--output', type=Path, default=Path('results/rtr28.json'))
    p.add_argument('--max-tokens', type=int, default=33)
    args = p.parse_args()
    if args.max_tokens < 2:
        p.error('--max-tokens must allow at least one decode step')
    from vendor.lamq.tokenizer import Tekken
    from vk_engine import Engine
    tok = Tekken(args.model)
    cases = []
    for prompt in PROMPTS:
        for mode in ('baseline', 'rtr28', 'rtr28', 'baseline'):
            cases.append(run_case(Engine, tok, args.model, args.gpu, prompt, mode, args.max_tokens))
            print(len(cases), mode, cases[-1]['decode_steps'], cases[-1]['decode_tokens_per_second'], flush=True)
    aggregate = {}
    for mode in ('baseline', 'rtr28'):
        group = [case for case in cases if case['mode'] == mode]
        steps = sum(case['decode_steps'] for case in group)
        seconds = sum(case['decode_seconds'] for case in group)
        aggregate[mode] = dict(decode_steps=steps, decode_seconds=seconds,
                               decode_tokens_per_second=steps / seconds if seconds else None)
    baseline = aggregate['baseline']['decode_tokens_per_second']
    rtr = aggregate['rtr28']['decode_tokens_per_second']
    result = dict(model=args.model.name, gpu=args.gpu, max_tokens=args.max_tokens,
                  cases=cases, aggregate=aggregate,
                  rtr_over_baseline=rtr / baseline if baseline and rtr is not None else None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()
