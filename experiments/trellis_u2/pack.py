"""Write a new pack from the pinned H64 control and 80 verified U2 half-layers."""

import hashlib
import json
import shutil
import struct

official = "496135d9dde2ac065ca28f6be433a767fc6721ef8f6fde02d54b2e993a9e7bbf"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha(x):
    return hashlib.sha256(x).hexdigest()


def sections(path):
    with path.open("rb") as f:
        h = f.read(65536)
    rec = {}
    for i in range(struct.unpack_from("<I", h, 12)[0]):
        k, o, n, d = struct.unpack_from("<64sQQ32s", h, 64 + i * 128)
        rec[k.rstrip(b"\0").decode()] = (o, n, d.hex(), i)
    return rec


def part(path, key):
    o, n, h, _ = sections(path)[key]
    with path.open("rb") as f:
        f.seek(o)
        v = f.read(n)
    assert len(v) == n and sha(v) == h
    return v


def section_digest(f, offset, size):
    h = hashlib.sha256()
    f.seek(offset)
    while size:
        a = f.read(min(size, 8 << 20))
        if not a:
            raise EOFError()
        h.update(a)
        size -= len(a)
    return h.digest()


fmt = "trellis-u2-mad15-vertical8-fwht128-f32-v1"


def layout(source):
    lines = part(source, "experts.layout").splitlines(keepends=True)
    assert len(lines) == 42 and b"# format trellis-h64-circular-v1 " in lines[1]
    mark = ("# format " + fmt + "\n").encode()
    lines[1] = mark + b"#" + b" " * (len(lines[1]) - len(mark) - 2) + b"\n"
    for l in range(40):
        assert lines[l + 2] == f"{l} 224 224 {l * 226492416} 884736 224\n".encode()
        lines[l + 2] = f"{l} 226 226 {l * 226492416} 884736 226\n".encode()
    out = b"".join(lines)
    assert len(out) == sections(source)["experts.layout"][1]
    return out


def meta(source, rows):
    buf = part(source, "meta")
    m = json.loads(buf)
    assert m["name"] == m["gguf_kv"]["general.name"] == "Qwen4-35B-A3B Trellis H64 2.25bpw"
    assert m["checkpoint"]["experts"]["type_id"] == 224
    m["name"] = m["gguf_kv"]["general.name"] = "Qwen4-35B-A3B U2 MAD15 2.25bpw"
    m["checkpoint"]["experts"] = dict(
        format=fmt, type_id=226, bits_per_weight=2.25, layer_sha256=rows
    )
    raw = json.dumps(m, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    assert len(raw) <= len(buf)
    out = raw.ljust(len(buf), b" ")
    assert json.loads(out) == m
    return out


def materialize(source, folder, candidate, identity):
    f = candidate.with_suffix(".partial")
    if candidate.exists() or f.exists() or digest(source) != official:
        raise ValueError("Expected a fresh destination and the pinned 2.25 MTP control")
    sec = sections(source)
    offsets = sec["experts"]
    assert offsets[1] == 9059696640
    evidence = {}
    hashes = {}
    with source.open("rb") as old, f.open("xb") as new:
        shutil.copyfileobj(old, new, 8 << 20)
    assert digest(f) == official
    print("control copy verified", flush=True)
    with f.open("r+b") as out:
        out.seek(offsets[0])
        for l in range(40):
            h = hashlib.sha256()
            for first in (0, 128):
                name = f"{l:02}-{first:03}"
                path = folder / (name + ".json")
                row = json.loads(path.read_bytes())
                assert row["layer"] == l and row["first"] == first and row["identity"] == identity
                assert [v["width"] for v in row["results"]] == [2048, 512]
                assert all(
                    0 <= v["max_residual"] <= 0.003 and set(v["failure"]) <= set(v["fp64"])
                    for v in row["results"]
                )
                raw = path.with_suffix(".bin").read_bytes()
                assert len(raw) == 884736 * 128 and sha(raw) == row["sha256"]
                evidence[name] = row["sha256"]
                h.update(raw)
                out.write(raw)
            hashes[str(l)] = h.hexdigest()
        assert out.tell() == offsets[0] + offsets[1]
        for k, raw in [("experts.layout", layout(source)), ("meta", meta(source, hashes))]:
            assert len(raw) == sec[k][1]
            out.seek(sec[k][0])
            out.write(raw)
        for k in ("experts.layout", "experts", "meta"):
            pos, n, _, idx = sec[k]
            result = section_digest(out, pos, n)
            out.seek(64 + 128 * idx + 80)
            out.write(result)
    assert f.stat().st_size == source.stat().st_size
    after = sections(f)
    assert {k for k in sec if after[k] != sec[k]} == {"experts.layout", "meta", "experts"}
    with f.open("rb") as out:
        for i in range(40):
            assert (
                section_digest(out, offsets[0] + 226492416 * i, 226492416).hex() == hashes[str(i)]
            )
    assert part(f, "experts.layout") == layout(source) and part(f, "meta") == meta(source, hashes)
    result = dict(
        sha_candidate=digest(f),
        sha_source=official,
        bytes=f.stat().st_size,
        format=fmt,
        layers=hashes,
        halves=evidence,
        methods=identity,
    )
    f.rename(candidate)
    return result
