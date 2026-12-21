"""Compare nested Qwen3 calibration sizes on the same two evaluation files."""
import json
import re
import numpy as np
from tokenizers import Tokenizer
from qwen3_quality import ROOT, OUT, digest, evaluate


def grams(tokens):
    return {tuple(tokens[i:i+32]) for i in range(len(tokens)-31)}


def paired(log, baseline, chunks):
    # llama-perplexity prints cumulative PPL rounded to four decimals.
    # Every block contributes the same number of targets.
    def losses(path):
        pairs = re.findall(r'\[(\d+)\]([0-9.]+),',path.read_text(errors='replace'))
        assert [int(i) for i,_ in pairs] == list(range(1,chunks+1))
        mean = np.log([float(p) for _,p in pairs])
        return np.diff(mean*np.arange(1,chunks+1),prepend=0.)
    delta = losses(log)-losses(baseline)
    return dict(blocks_improved=int((delta<0).sum()),delta_nll_approx=delta.tolist())


def main():
    results = ROOT/'results/trellis-amd'
    reference = json.loads((results/'qwen3-quality.json').read_text())
    tokenizer = Tokenizer.from_file(str(ROOT/'build/Qwen3-8B/tokenizer.json'))
    modes = ['LDLQ','LDLQ49k','LDLQ98k']
    calibration = {}
    seen = set()
    for mode,suffix,size in zip(modes,['','-x3','-x6'],[1,3,6]):
        path = ROOT/f'build/qwen3-calibration{suffix}/ids.npy'
        ids = np.load(path)
        assert ids.shape == (64*size,256)
        unique = set(map(tuple,ids))
        assert seen <= unique and len(unique)==len(ids)
        seen = unique
        calibration[mode] = dict(positions=ids.size,sha256=digest(path))
    assert calibration['LDLQ']['sha256']==reference['calibration']['ids_sha256']
    train = grams(ids.ravel().tolist())
    report = dict(calibration=calibration)
    for path in [ROOT/'refs/qwen3-ppl/README.md.fixture',OUT/'heldout.txt']:
        base = reference[path.name.removesuffix(".fixture")]
        assert digest(path)==base['sha256']
        assert not grams(tokenizer.encode(path.read_text(encoding='utf8'),add_special_tokens=False).ids)&train
        baseline = OUT/f'{path.stem}-LDLQ.log'
        if not baseline.exists():
            evaluate('LDLQ',path,base['chunks'],base['ub'])
        assert f"PPL = {base['results']['LDLQ']['ppl']:.4f}" in baseline.read_text(errors='replace')
        row = dict(sha256=digest(path),chunks=base['chunks'],ub=base['ub'],LDLQ=base['results']['LDLQ'])
        for mode in modes[1:]:
            item = evaluate(mode,path,base['chunks'],base['ub'])
            item.update(paired(OUT/f'{path.stem}-{mode}.log',baseline,base['chunks']))
            item['change_pct'] = 100*(item['ppl']/row['LDLQ']['ppl']-1)
            row[mode] = item
        report[path.name.removesuffix(".fixture")] = row
    (results/'qwen3-calibration-scale.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
