"""Run a native, filterable HIP 7 search process and verify its last result."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from ember_multi import load
from qwen3_trellis import levels
from search_tune import validate_equal


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def replay(folder):
    ref = json.loads(Path("results/trellis-amd/ember-search.json").read_bytes())["control"]
    case = ref["cases"]["1-last"]
    weights, table = load(1, "last")[2], levels()
    validate_equal(case["weights"], sha256(weights).hexdigest())
    validate_equal(ref["table"], sha256(table).hexdigest())
    binaries = {name: digest(folder/name)
                for name in ("ember_trace.exe", "trellis_tiled.dll", "amdhip64_7.dll")}
    with TemporaryDirectory(dir=folder) as temp:
        src, dst = Path(temp)/"input.bin", Path(temp)/"output.bin"
        with src.open("wb") as stream:
            table.tofile(stream)
            weights.tofile(stream)
        subprocess.run([folder/"ember_trace.exe", src, dst], check=True, timeout=90)
        data = dst.read_bytes()
        split = case["blocks"]*72
        hashes = [sha256(data[:split]).hexdigest(), sha256(data[split:]).hexdigest()]
        validate_equal(case["trial_packed"], hashes)
        return dict(case="1-last", binaries=binaries, final_trial_packed=hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(replay(parser.parse_args().folder.resolve()), indent=2))
