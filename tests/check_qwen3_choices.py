"""Verify the C++ scorer on a normal question and both multi-batch prompts."""

import json
import subprocess
import numpy as np

from qwen3_mmlu import BUILD, EXE, ROOT, digest


def main():
    report = json.loads((ROOT / "results/trellis-amd/qwen3-mmlu-256.json").read_text())
    folder = BUILD / "qwen3-mmlu-256"
    path = folder / "inputs.txt"
    assert digest(path) == report["inputs_sha256"]
    lines = path.read_text().splitlines()
    header = lines[0].split()
    rows = [0] + [i for i, line in enumerate(lines[1:]) if int(line.split()[1]) > 512]
    assert len(rows) == 3
    work = folder / "check"
    work.mkdir(exist_ok=True)
    inputs, results = work / "choices.txt", work / "choices-output.txt"
    header[0] = str(len(rows))
    inputs.write_text(" ".join(header) + "\n" + "\n".join(lines[i + 1] for i in rows) + "\n")
    model = BUILD / "Qwen3-8B-Joint.gguf"
    assert digest(model) == report["models"]["Joint"]["gguf_sha256"]
    with (work / "choices.log").open("wb") as log:
        subprocess.run(
            [EXE, model, "-1", inputs, results], stdout=log, stderr=subprocess.STDOUT, check=True
        )
    scores = np.loadtxt(results)
    expected = np.loadtxt(folder / "Joint.txt")[rows]
    np.testing.assert_array_equal(scores[:, 0], expected[:, 0])
    np.testing.assert_allclose(scores[:, 1:], expected[:, 1:], rtol=0, atol=1e-4)
    print("C++ scorer matches the original logits on rows", scores[:, 0].astype(int).tolist())


if __name__ == "__main__":
    main()
