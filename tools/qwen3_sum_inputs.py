"""Capture dense Qwen FFN inputs for matched individual and joint fits."""
import numpy as np
import torch
from tokenizers import Tokenizer
from qwen3_calibrate import ROOT, MODEL, forward

OUT = ROOT/'build/qwen3-sum'
TRAIN = 48*256


def capture():
    OUT.mkdir(exist_ok=True)
    id_file = ROOT/'build/qwen3-calibration-x6/ids.npy'
    if not id_file.exists():
        id_file = ROOT/'build/qwen3-calibration-x6-ids.npy'
    ids = np.load(id_file)
    rng = np.random.default_rng(42)
    train = np.concatenate([g[rng.choice(len(g),n,replace=False)] for g,n in
                            zip(np.split(ids,[192,288]),(24,12,12))])
    tok = Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    text = (ROOT/'build/qwen3-eval/heldout.txt').read_text(encoding='utf8')
    dev = np.array(tok.encode(text,add_special_tokens=False).ids[:4096]).reshape(-1,256)
    batch = np.concatenate([train,dev])
    np.save(OUT/'ids.npy',batch)
    def visit(x,i,name,_,last):
        if name=='up':
            assert last and len(x)==64
            np.save(OUT/f'{i}.npy',x.reshape(-1,4096).cpu().numpy())
    forward(torch.from_numpy(batch).to('cuda'),lambda _:None,visit)


if __name__ == '__main__':
    capture()
