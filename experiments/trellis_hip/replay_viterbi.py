"""Replay all three HIP builds against their original 256-expert payloads."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from hip_encoder import HipEncoder
from qwen3_trellis import levels
from qwen_layer import inputs, prepare_group, check_repeat, WIDTH, MID, N, SIZE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "trace", "root"):
        parser.add_argument("--" + key, type=Path, required=True)
    opts = parser.parse_args()
    data = inputs(opts)
    counts = data[4]
    batch = 16
    with ExitStack() as stack:
        sessions, controls = {}, {}
        hashes = {}
        for mode, directory, filename in [
            ("off", "qwen33-w4", "our-layer"),
            ("reset", "qwen33-reset", "our-layer-reset"),
            ("circular", "qwen33-circular", "our-layer-circular"),
        ]:
            path = opts.root / directory / filename
            payload = np.memmap(path.with_suffix(".bin"), dtype="u1", mode="r").reshape(N, 3, SIZE)
            if sha256(payload).hexdigest() != json.loads(path.with_suffix(".json").read_bytes())["sha256"]:
                raise ValueError(f"{mode}: invalid control")
            controls[mode] = payload
            dll = opts.root / ("vit-final-" + mode) / "trellis_tiled.dll"
            hashes[mode] = sha256(dll.read_bytes()).hexdigest()
            if mode == "circular":
                try:
                    with HipEncoder(dll, 64, 1, levels()):
                        raise AssertionError("Implicit circular format permitted")
                except ValueError as exc:
                    if "block format" not in str(exc):
                        raise
            sessions[mode] = [stack.enter_context(
                HipEncoder(dll, n, rows, levels(), batch_size=batch, circular=mode == "circular"))
                for n, rows in ((WIDTH, 2 * MID), (MID, WIDTH))]
            if sessions[mode][0].search_mode != ("off", "reset", "circular").index(mode):
                raise ValueError("Wrong DLL")
        for start in range(0, N, batch):
            group = slice(start, start + batch)
            w, gram = prepare_group(data, range(start, start + batch))
            for mode, pair in sessions.items():
                for i, worker in enumerate(pair):
                    worker.prepare_moments(gram[i], counts[group])
                    packed = worker.encode_batch(w[i])
                    ref = controls[mode][group, slice(2, 3) if i else slice(0, 2)]
                    check_repeat(packed.reshape(ref.shape), ref)
            print("Matched", start + batch)
    (opts.root / "viterbi-replay.json").write_text(json.dumps(hashes, indent=2))


if __name__ == "__main__":
    main()
