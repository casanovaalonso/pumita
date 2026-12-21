"""Paired perplexity and held-out FFN error for the dense Qwen3 scale fits."""
import hashlib
import json
import sys

import numpy as np
from tokenizers import Tokenizer
from qwen3_calibration_scale import grams, paired
from qwen3_quality import ROOT, OUT, digest, evaluate

sys.path.insert(0, str(ROOT/'tools'))
from qwen3_joint import SOURCE, MODES, GROUPS, TRAIN, OUT as CACHE, apply_gain, gguf

RESULTS = ROOT/'results/trellis-amd'
BASE = 'LDLQ98k'


def verify_inputs():
    ref = json.loads((RESULTS/'qwen3-calibration-scale.json').read_text())
    ids = ROOT/'build/qwen3-calibration-x6-ids.npy'
    if not ids.exists():
        ids = ROOT/'build/qwen3-calibration-x6/ids.npy'
    assert digest(ids) == ref['calibration'][BASE]['sha256']
    calibration = np.load(ids)
    batch = np.load(CACHE/'ids.npy')
    train = batch[:TRAIN//256]
    assert len(set(map(tuple,train))) == TRAIN//256
    assert set(map(tuple,train)) <= set(map(tuple,calibration))
    seen = grams(calibration.ravel().tolist())
    tok = Tokenizer.from_file(str(ROOT/'build/Qwen3-8B/tokenizer.json'))
    for path in (ROOT/'refs/qwen3-ppl/README.md.fixture', OUT/'heldout.txt'):
        assert digest(path) == ref[path.name.removesuffix(".fixture")]['sha256']
        tokens = tok.encode(path.read_text(encoding='utf8'),add_special_tokens=False).ids
        assert not grams(tokens) & seen
    np.testing.assert_array_equal(batch[TRAIN//256:].ravel(), tokens[:4096])
    return ref


def verify_weights(mode):
    path = ROOT/f'build/Qwen3-8B-{mode}.gguf'
    assert path.stat().st_size == SOURCE.stat().st_size
    stats = dict(bytes=path.stat().st_size)
    if mode != BASE:
        src, dst = gguf.GGUFReader(SOURCE), gguf.GGUFReader(path)
        assert dst.fields['trellis.encoder'].contents().strip() == 'ldlq-'+mode.lower()
        layers = {f'blk.{i}.ffn_up.weight':i for i in range(36)}
        gains = np.empty((len(layers),12288),dtype='f4')
        for a,b in zip(src.tensors,dst.tensors,strict=True):
            assert a.name == b.name and a.tensor_type == b.tensor_type
            expected = a.data
            if a.name in layers:
                i = layers.pop(a.name)
                gain = np.load(CACHE/f'{mode}-{i}.npy')
                assert gain.shape == (12288,) and np.all((gain >= .8) & (gain <= 1.2))
                gains[i] = gain
                expected = apply_gain(a.data,gain)
                assert np.isfinite(expected.reshape(-1,18)[:,:2].copy().view('<f2')).all()
                assert not np.array_equal(expected,a.data)
            assert np.array_equal(expected.view('u1'),b.data.view('u1')), a.name
        assert not layers
        stats.update(at_lower_bound=float((gains == .8).mean()),
                     at_upper_bound=float((gains == 1.2).mean()),
                     mean_gain=float(gains.mean()))
    with path.open('rb') as f:
        stats['sha256'] = hashlib.file_digest(f,'sha256').hexdigest()
    return stats


def layer_summary(layers):
    summary = {}
    for name in ('base', *MODES):
        data = [layer[name] for layer in layers]
        summary[name] = dict(
            mean_relative_l2=float(np.mean([x['relative_l2'] for x in data])),
            layers_improved=sum(x['sum_sq'] < layer['base']['sum_sq']
                                for x,layer in zip(data,layers)),
            **{key:sum(x[key] for x in data) for key in ('sum_sq','individual_sq','cross')})
    for group,joint in [('Group','Joint'),('GroupVis','JointVis')]:
        summary[joint]['layers_better_than_group'] = sum(
            layer[joint]['sum_sq'] < layer[group]['sum_sq'] for layer in layers)
        summary[joint]['compensation_vs_group'] = sum(
            layer[joint]['individual_sq'] > layer[group]['individual_sq']
            and layer[joint]['sum_sq'] < layer[group]['sum_sq'] for layer in layers)
    return summary


def main():
    ref = verify_inputs()
    layers = [json.loads((CACHE/f'loss-{i}.json').read_text()) for i in range(36)]
    report = dict(groups=GROUPS,fit_tokens=TRAIN,ids_sha256=digest(CACHE/'ids.npy'),
                  ffn=layer_summary(layers),models={})
    for mode in (BASE,*MODES):
        report['models'][mode] = verify_weights(mode)
        print('Verified',mode,flush=True)
    for path in (OUT/'heldout.txt', ROOT/'refs/qwen3-ppl/README.md.fixture'):
        config = ref[path.name.removesuffix(".fixture")]
        row = {key:config[key] for key in ('sha256','chunks','ub')}
        for mode in (BASE,*MODES):
            item = evaluate(mode,path,row['chunks'],row['ub'])
            if mode != BASE:
                item.update(paired(OUT/f'{path.stem}-{mode}.log',
                                   OUT/f'{path.stem}-{BASE}.log',row['chunks']))
                item['change_pct'] = 100*(item['ppl']/row[BASE]['ppl']-1)
            row[mode] = item
        report[path.name.removesuffix(".fixture")] = row
    report['layers'] = layers
    (RESULTS/'qwen3-joint-quality.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
