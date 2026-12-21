"""Single-stream Qwen3 decode, refusing any model allocation on the host."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'build/decode'
PROMPT = 'Los tres primeros números primos son'
SCALAR = 'GGML_VK_TRELLIS2_SCALAR'


def run(name, rep, tokens):
    model = 'T2' if name == 'scalar' else name
    env = os.environ.copy()
    env.pop(SCALAR,None)
    if name == 'scalar':
        env[SCALAR] = '1'
    path = ROOT/f'build/Qwen3-8B-{model}.gguf'
    args = [ROOT/'build/amd-fork/bin/llama-completion.exe','-m',path,'--device','Vulkan0',
            '-ngl','all','--fit','off','--load-mode','mmap','-ot','token_embd.weight=Vulkan0',
            '-c','2048','-b','32','-ub','1','--no-conversation','--simple-io','--temp','0',
            '--seed','42','--ignore-eos','--no-display-prompt','--verbose','-t','6',
            '-n',str(tokens),'-p',PROMPT]
    proc = subprocess.run(args,cwd=ROOT,env=env,capture_output=True,timeout=180)
    prefix = OUT/f'qwen3-{name}-{rep}'
    prefix.with_suffix('.log').write_bytes(proc.stderr)
    prefix.with_suffix('.out').write_bytes(proc.stdout)
    proc.check_returncode()
    log = proc.stderr.decode(errors='replace')
    allocations = re.findall(r'([\w:]+) model buffer size =\s+([\d.]+) MiB', log)
    if ('offloaded 37/37 layers to GPU' not in log or not allocations or
            any(dev!='Vulkan0' and float(mib)>0 for dev,mib in allocations) or
            'Vulkan0 KV buffer size' not in log or 'MoE cache size' in log):
        raise RuntimeError(f'Check residency in {prefix}.log: {allocations}')
    match = re.search(r'(?<!prompt )eval time =\s+([\d.]+) ms /\s+(\d+) runs',log)
    if not match or int(match[2]) != tokens-1:
        raise RuntimeError('Generation stopped early')
    result = dict(mode=name,rep=rep,bytes=path.stat().st_size,
                  weights_mib=sum(float(mib) for dev,mib in allocations if dev=='Vulkan0'),
                  runs=int(match[2]),ms=float(match[1]),tps=1000*int(match[2])/float(match[1]),
                  output_sha256=hashlib.sha256(proc.stdout).hexdigest())
    print(result,flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokens',type=int,default=128)
    parser.add_argument('--modes',nargs='+',default=['Q8_0','scalar','T2','Q2_K'])
    parser.add_argument('--rounds',type=int,default=4)
    parser.add_argument('--output',type=Path,default=ROOT/'results/trellis-amd/qwen3-decode.json')
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    samples = []
    for rep in range(args.rounds):
        for name in (args.modes[::-1] if rep%2 else args.modes):
            samples.append(run(name,rep,args.tokens))
    summary = {k:statistics.median(s['tps'] for s in samples if s['mode']==k) for k in args.modes}
    args.output.write_text(json.dumps(dict(prompt=PROMPT,median_tps=summary,samples=samples),
                                     indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    print(summary)
