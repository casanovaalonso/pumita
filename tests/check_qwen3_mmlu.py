"""Reconcile the 256-question pilot with its fixed prompt set and raw logits."""
import json
import math
import numpy as np
from qwen3_mmlu import ROOT, BUILD, MODES, digest, prepare


def exact_mcnemar(lost, gained):
    """Two-sided conditional test on the questions where only one model is right."""
    n = lost + gained
    return min(1., 2 * sum(math.comb(n,i) for i in range(min(lost,gained)+1)) / (2**n))


def check():
    folder = BUILD/'qwen3-mmlu-256'
    tmp = folder/'check'
    tmp.mkdir(exist_ok=True)
    sample = prepare(tmp,256)
    # Fixed after checking each input against LookAtMyQuant 2de6663 score_mmlu.
    assert sample['inputs_sha256'] == '93eb069d6bbc11cdf196823bec20c7c2d06e6355f7fdbadacc31c10d2b103446'
    assert digest(folder/'inputs.txt') == sample['inputs_sha256']
    assert len(set(sample['subjects'])) == 53
    def grams(ids):
        return set(zip(*(ids[i:] for i in range(32))))
    seen = grams(np.load(BUILD/'qwen3-calibration-x6-ids.npy').ravel().tolist())
    prompts = (folder/'inputs.txt').read_text().splitlines()[1:]
    for row in prompts:
        _,n,*ids = map(int,row.split())
        assert len(ids)==n and not grams(ids) & seen
    results = ROOT/'results/trellis-amd'
    report = json.loads((results/'qwen3-mmlu-256.json').read_text())
    reference = json.loads((results/'qwen3-joint-quality.json').read_text())
    for k,v in sample.items():
        assert report[k] == v
    gold = np.array(report['gold'])
    preds = {}
    for name in MODES:
        model = report['models'][name]
        if name != 'BF16':
            assert model['gguf_sha256'] == reference['models'][name]['sha256']
        data = np.loadtxt(folder/f'{name}.txt')
        assert data.shape == (256,5) and np.isfinite(data).all()
        np.testing.assert_array_equal(data[:,0],report['rows'])
        preds[name] = pred = np.argmax(data[:,1:],axis=1)
        np.testing.assert_array_equal(pred,model['pred'])
        assert model['correct'] == (pred==gold).sum() and model['acc'] == (pred==gold).mean()
    for key,stats in report['pairs'].items():
        a,b = key.split('->')
        p,q = preds[a],preds[b]
        assert stats['changed'] == np.count_nonzero(p!=q)
        wrong_both = np.count_nonzero((p!=q)&(p!=gold)&(q!=gold))
        assert stats['lost'] + stats['gained'] + wrong_both == stats['changed']
        assert stats['gained'] - stats['lost'] == (q==gold).sum() - (p==gold).sum()
        print(key,stats,'McNemar p',exact_mcnemar(stats['lost'],stats['gained']))
    print('MMLU audit passed')


if __name__ == '__main__':
    check()
