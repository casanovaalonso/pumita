"""Verify every expected MoE layer participates in llama.cpp's MCT1 cache trace."""
import collections
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from ldlq_gguf import MOE_BLOCKS


def check(path):
    data = memoryview(path.read_bytes())
    pos = 0

    def read(fmt):
        nonlocal pos
        record = struct.Struct("<"+fmt)
        value = record.unpack_from(data, pos)
        pos += record.size
        return value

    magic, layers, top, groups = read("4sIII")
    assert magic == b"MCT1" and layers == 40 and top == 10
    expected = set(MOE_BLOCKS.values())
    mapped = {}
    for _ in range(groups):
        device, experts, count = read("III")
        blocks = read(f"{count}I")
        assert experts == 512 and not mapped.keys() & set(blocks)
        *_, matrices = read("ddQQQI")
        sizes = read(f"{matrices}Q")
        assert sizes in ((884736,884736), (1671168,1671168)), sizes
        mapped.update(dict.fromkeys(blocks,sizes[0]))
        print("device",device,"blocks",blocks,"bytes per matrix",sizes)
    assert mapped.keys() == expected
    visits = collections.Counter()
    while pos < len(data):
        layer, used, n = read("iii")
        assert layer in expected and used == top and n > 0 and n%used == 0
        ids = read(f"{n}i")
        assert min(ids) >= 0 and max(ids) < 512
        for start in range(0,n,used):
            assert len(set(ids[start:start+used])) == used
        visits[layer] += n//used
    assert visits.keys() == expected and len(set(visits.values())) == 1, visits
    print("positions per layer",min(visits.values()),"expert requests",sum(visits.values())*top)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
