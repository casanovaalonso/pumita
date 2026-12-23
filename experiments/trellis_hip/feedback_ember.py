"""Separate feedback reduction order from the Trellis RMS on Ember block 1."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from check_ember import row_error
from compare import GPU, parity
from compare_ember import inputs
from hip_encoder import HipEncoder
from quant_amd.gguf_encoder import encode, prepare_gram
from qwen3_trellis import init_device, levels


def audit(path, history, hip, split, rounded_vk, original_vk):
    table = levels()
    report = {"numpy": np.__version__, "sha256": {
        str(label): sha256(file.read_bytes()).hexdigest() for label, file in
        {"hip": hip, "split": split, "rounded": rounded_vk.parent/"trellis_encode.spv",
         "original": original_vk.parent/"trellis_encode.spv"}.items()}}
    for key, g, w, archive, counts, recipe in inputs(path, history, table):
        outputs = {}
        for label, dll in (("hip", hip), ("split", split)):
            with HipEncoder(dll, w.shape[2], 1024, table, batch_size=32) as worker:
                worker.prepare_batch(g)
                outputs[label] = worker.encode_batch(w)
        for label, dll in (("original", original_vk), ("rounded", rounded_vk)):
            device = init_device(GPU, dll=str(dll.resolve()))
            try:
                bank = []
                for gram, expert in zip(g, w, strict=True):
                    factor = prepare_gram(gram)
                    parts = np.split(expert, 2 if key == "first" else 1)
                    bank.append(np.concatenate([encode(device, p, table, factor) for p in parts]))
                outputs[label] = np.stack(bank)
            finally:
                device.close()
        np.testing.assert_array_equal(outputs["original"], archive)
        np.testing.assert_array_equal(outputs["rounded"], outputs["split"])
        changed = (outputs["hip"] != archive).reshape(32, 1024, -1, 18)
        rows = []
        for i, r in np.argwhere(changed.any((2, 3))):
            losses = {label: row_error(a[i, r], table, w[i, r], g[i])
                      for label, a in outputs.items()}
            rows.append(dict(expert=int(i), rows_seen=int(counts[i]), row=int(r),
                             blocks=np.flatnonzero(changed[i, r].any(1)).tolist(), mse=losses))
        report[key] = dict(rows=rows, vs_archive={k: parity(v, archive) for k, v in outputs.items()})
        report["recipe"] = recipe
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("path", "history", "hip", "split", "rounded_vk", "original_vk"):
        parser.add_argument(arg, type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
