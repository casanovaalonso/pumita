"""Extract a pinned HF snapshot using bounded range requests. Validate metadata, sizes and hashes before publishing. Retain the original manifest and params with offset provenance."""
from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import json
import os
import shutil
import struct
import tempfile
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

SUPPORTED_RATES = ("rtr2", "rtr2p25", "lm8")
DEFAULT_ROOT = ("https://huggingface.co/shinmegamiboson/"
                "Mistral-5-Nano-LookAtMyQuant-32GB/resolve/"
                "77a3aa6bf6e845567c03c86bc7cb4ae9aa500fee")
RECORD0_SHA256_LAYER5 = "0b0bac196432f6ddce11a0561708eae48f7c39682975b0fe1a37c70af4afb00e"
RECORD0_SHA256_LAYER7 = "edf549c37dfc1c5d813a5007cd752cff444f5c9dee9dab4ca992164d670c49c3"
ITEMSIZE = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "U8": 1, "I8": 1,
            "I16": 2, "I32": 4, "I64": 8, "BOOL": 1}

# (suffix without layer prefix, dtype, shape in storage order)
BLOCK_TENSORS = [
    ("gate.weight", "BF16", [512, 3072]),
    ("router_biases", "F32", [512]),
    ("routed_expert_down_proj.weight", "BF16", [768, 3072]),
    ("routed_expert_norm.weight", "BF16", [768]),
    ("routed_expert_up_proj.weight", "BF16", [3072, 768]),
    ("shared_experts.w1.weight.codes", "U8", [4096, 3072]),
    ("shared_experts.w1.weight.scales", "F16", [4096]),
    ("shared_experts.w2.weight.codes", "U8", [3072, 4096]),
    ("shared_experts.w2.weight.scales", "F16", [3072]),
]
SHARED_SEEDS = {
    "layers.5.shared_experts.w1.weight": 4189132692,
    "layers.5.shared_experts.w2.weight": 970585288,
    "layers.7.shared_experts.w1.weight": 530987878,
    "layers.7.shared_experts.w2.weight": 1769518259,
}
CODEBOOK_SPECS = {"rtr2": 4096, "lm8": 256, "rtr2p25": 4096}
_MAX_FULL_BYTES = 64 << 20


def _torch_version():
    try:
        return importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        return None


class ExtractError(RuntimeError):
    """Invalid transport, unknown rate or corrupt data."""


def _hdr(headers, name):
    name = name.lower()
    for k, v in (headers or {}).items():
        if k.lower() == name:
            return v
    return None


def _open_url(url, headers, timeout=120):
    """Open the URL and return the unread response, including HTTP errors."""
    req = urllib.request.Request(url, headers=headers)
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        return exc


def _default_fetch(url, headers, timeout=120):
    """Return the open response without reading it."""
    return _open_url(url, headers, timeout=timeout)


def _resp_status(resp):
    return getattr(resp, "status", None) or getattr(resp, "code", None)


def _resp_headers(resp):
    try:
        return dict(resp.headers or {})
    except Exception:
        return {}


def _close(resp):
    try:
        resp.close()
    except Exception:
        pass


def _call_fetch(fetch, url, headers, timeout):
    try:
        return fetch(url, headers, timeout=timeout)
    except TypeError:
        return fetch(url, headers)


def _parse_content_range(value, start, end, total):
    """Validate Content-Range before reading the response and return the total."""
    if value is None:
        raise ExtractError("206 missing Content-Range")
    try:
        unit, spec = value.strip().split(None, 1)
        if unit.lower() != "bytes":
            raise ValueError(unit)
        rng, sep, tot = spec.partition("/")
        if not sep:
            raise ValueError("missing total")
        s_str, _, e_str = rng.partition("-")
        s, e = int(s_str), int(e_str)
        t = int(tot)
    except (ValueError, AttributeError) as exc:
        raise ExtractError(f"Content-Range unreadable: {value!r}") from exc
    if s != start or e != end:
        raise ExtractError(
            f"range mismatch: requested bytes={start}-{end}, served bytes={s}-{e}")
    if t <= end:
        raise ExtractError(f"Content-Range impossible total: {t} <= end {end}")
    if total is not None and t != total:
        raise ExtractError(f"Content-Range total {t} != expected {total}")
    return t


def read_range(url, start, size, *, fetch=None, timeout=120, total=None):
    """Read exactly [start, start+size). Validate HTTP 206 and range headers before reading at most size + 1 bytes. Always close the response."""
    if start < 0 or size <= 0:
        raise ExtractError(f"invalid range: start={start} size={size}")
    end = start + size - 1
    fetch = fetch or _default_fetch
    resp = _call_fetch(fetch, url, {"Range": f"bytes={start}-{end}"}, timeout)
    try:
        status = _resp_status(resp)
        if status != 206:
            raise ExtractError(
                f"{url}: expected 206 with Range, got {status} "
                f"({'ignores Range' if status == 200 else 'unexpected status'})")
        headers = _resp_headers(resp)
        _parse_content_range(_hdr(headers, "Content-Range"), start, end, total)
        cl = _hdr(headers, "Content-Length")
        if cl is not None:
            try:
                if int(cl) != size:
                    raise ExtractError(
                        f"{url}: Content-Length {cl} != {size} requested")
            except ValueError as exc:
                raise ExtractError(f"{url}: Content-Length unreadable: {cl!r}") from exc
        body = resp.read(size + 1)
        if len(body) != size:
            raise ExtractError(
                f"{url}: body {'too long' if len(body) > size else 'truncated'}: "
                f"{len(body)} bytes != {size} requested")
        return body
    finally:
        _close(resp)


def _fetch_full(url, fetch=None, timeout=120):
    """Require HTTP 200 and bound the read size for a small complete file."""
    fetch = fetch or _default_fetch
    resp = _call_fetch(fetch, url, {}, timeout)
    try:
        if _resp_status(resp) != 200:
            raise ExtractError(f"{url}: expected 200, got {_resp_status(resp)}")
        body = resp.read(_MAX_FULL_BYTES + 1)
        if len(body) > _MAX_FULL_BYTES:
            raise ExtractError(f"{url}: full file exceeds {_MAX_FULL_BYTES} B")
        return body
    finally:
        _close(resp)


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _manifest_entry(manifest, name):
    entry = ((manifest or {}).get("files") or {}).get(name)
    if (not isinstance(entry, dict) or type(entry.get("bytes")) is not int
            or entry["bytes"] <= 0 or not isinstance(entry.get("sha256"), str)
            or len(entry["sha256"]) != 64
            or any(c not in "0123456789abcdefABCDEF" for c in entry["sha256"])):
        raise ExtractError(f"{name}: missing or invalid files entry")
    return entry


def _check_manifest_entry(manifest, name, data_len, data_sha):
    """Require a complete entry and verify its byte count and SHA-256."""
    entry = _manifest_entry(manifest, name)
    if entry["bytes"] != data_len:
        raise ExtractError(
            f"{name}: bytes {data_len} != manifest {entry.get('bytes')}")
    want = str(entry.get("sha256", "")).lower()
    if data_sha.lower() != want:
        raise ExtractError(
            f"{name}: SHA-256 received {data_sha}, expected {want}")
    return entry


def _write_atomic(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def _download_streaming(url, size, fetch, timeout, total=None, dest_dir=None, chunk=64 << 20):
    """Download verified chunks into a temporary file in dest_dir."""
    fd, tmp = tempfile.mkstemp(prefix="extract_", dir=str(dest_dir) if dest_dir else None)
    os.close(fd)
    tmp_path = Path(tmp)
    written = 0
    try:
        with open(tmp_path, "wb") as f:
            while written < size:
                n = min(chunk, size - written)
                body = read_range(url, written, n, fetch=fetch,
                                  timeout=timeout, total=total)
                f.write(body)
                written += len(body)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    if written != size:
        tmp_path.unlink(missing_ok=True)
        raise ExtractError(f"{url}: downloaded {written} != {size} bytes")
    return tmp_path


def _validate_block_header(header, layer_id, spec, spine_bytes, data_base):
    """Validate all nine entries before requesting data. Offsets are relative to the end of the JSON header."""
    prefix = f"layers.{layer_id}."
    validated = []
    for suffix, dtype, shape in spec:
        name = prefix + suffix
        meta = header.get(name)
        if meta is None:
            raise ExtractError(f"{name}: key missing from header")
        if meta.get("dtype") != dtype:
            raise ExtractError(
                f"{name}: dtype {meta.get('dtype')!r} != expected {dtype!r}")
        got_shape = meta.get("shape")
        if not isinstance(got_shape, list) or any(type(d) is not int for d in got_shape) or got_shape != list(shape):
            raise ExtractError(
                f"{name}: shape {got_shape!r} != expected {list(shape)}")
        try:
            offsets = meta["data_offsets"]
            if not isinstance(offsets, list) or len(offsets) != 2 or any(type(v) is not int for v in offsets):
                raise ValueError("noninteger offsets")
            off0, off1 = offsets
        except Exception as exc:
            raise ExtractError(f"{name}: data_offsets unreadable") from exc
        if off0 < 0 or off1 <= off0:
            raise ExtractError(f"{name}: invalid data_offsets [{off0}, {off1})")
        n_elem = 1
        for d in shape:
            n_elem *= int(d)
        if off1 - off0 != n_elem * ITEMSIZE[dtype]:
            raise ExtractError(
                f"{name}: length {off1 - off0} != shape {shape} x {ITEMSIZE[dtype]} B")
        if spine_bytes is not None and data_base + off1 > spine_bytes:
            raise ExtractError(
                f"{name}: absolute end {data_base + off1} outside spine ({spine_bytes} B)")
        validated.append((name, dtype, list(shape), off0, off1))
    ordered = sorted(validated, key=lambda x: x[3])
    for previous, current in zip(ordered, ordered[1:]):
        if current[3] < previous[4]:
            raise ExtractError(f"{current[0]}: offsets overlap {previous[0]}")
    return validated


def _check_shared_seeds(manifest, layer_id):
    matrices = ((manifest or {}).get("spine") or {}).get("matrices") or {}
    for matrix_name, seed in SHARED_SEEDS.items():
        if f"layers.{layer_id}." not in matrix_name:
            continue
        info = matrices.get(matrix_name)
        if info is None:
            raise ExtractError(f"{matrix_name}: missing entry in spine.matrices")
        if info.get("rate") != "lm8":
            raise ExtractError(f"{matrix_name}: rate {info.get('rate')!r} != 'lm8'")
        if type(info.get("seed")) is not int or info["seed"] != seed:
            raise ExtractError(
                f"{matrix_name}: seed {info.get('seed')} != expected {seed}")


def extract_layer(root, ids, *, fetch=None, out=None, record0_sha256=None,
                  timeout=120, with_codebooks=True, block_spec=None,
                  strict_seeds=True):
    """Extract nine entries per layer. Stage on the same volume and publish the index last. Return a mapping from layer IDs to indexes."""
    fetch = fetch or _default_fetch
    out = Path(out) if out is not None else Path(__file__).resolve().parents[1] / "data"
    ids = tuple(int(i) for i in ids)
    if not ids:
        raise ExtractError("empty ids")
    if any(i < 0 for i in ids):
        raise ExtractError("negative ids")
    for layer_id in ids:
        layer = out / f"l{layer_id}"
        if _previous_layer(layer).exists():
            with _publication_lock(layer):
                _recover_publication(layer)
    revision = root.rstrip("/").rsplit("/", 1)[-1]

    manifest_bytes = _fetch_full(f"{root}/manifest.json", fetch, timeout)
    manifest = json.loads(manifest_bytes)
    params_bytes = _fetch_full(f"{root}/params.json", fetch, timeout)
    _check_manifest_entry(manifest, "params.json", len(params_bytes), _sha256(params_bytes))
    params = json.loads(params_bytes)
    layers = manifest.get("layers") or {}
    num_experts = (params.get("moe") or {}).get("num_experts")
    if type(num_experts) is not int:
        raise ExtractError("params.json: moe.num_experts must be an integer")
    if num_experts <= 0:
        raise ExtractError("params.json missing moe.num_experts")
    spine_entry = _manifest_entry(manifest, "spine.safetensors")
    spine_bytes = spine_entry.get("bytes")
    spine_sha = spine_entry.get("sha256")

    summaries = {}
    for layer_id in ids:
        key = str(layer_id)
        if key not in layers:
            raise ExtractError(f"layer {key} missing from manifest")
        entry = layers[key]
        rate = entry.get("rate")
        if rate not in SUPPORTED_RATES:
            raise ExtractError(
                f"layer {key}: rate {rate!r} not implemented "
                f"(supported: {SUPPORTED_RATES})")
        record_bytes = entry.get("record_bytes")
        if type(record_bytes) is not int:
            raise ExtractError(f"layer {key}: record_bytes must be an integer")
        if record_bytes <= 0:
            raise ExtractError(f"layer {key}: invalid record_bytes")
        expected_rate = {5: "rtr2", 7: "rtr2p25"}.get(layer_id, "rtr2")
        if rate != expected_rate:
            raise ExtractError(f"layer {key}: bank requires rate {expected_rate!r}, got {rate!r}")
        expected_bytes = {5: 1582592, 7: 1779200}.get(layer_id)
        if block_spec is None and expected_bytes and (num_experts != 512 or record_bytes != expected_bytes):
            raise ExtractError(f"layer {key}: invalid bank dimensions: {num_experts} records of {record_bytes} bytes; expected 512 of {expected_bytes}")
        bank_size = num_experts * record_bytes
        if block_spec is None:
            if layer_id not in (5, 7):
                raise ExtractError(f"layer {layer_id}: missing block schema")
            spec = BLOCK_TENSORS
        else:
            spec = block_spec
        if strict_seeds and layer_id in (5, 7):
            _check_shared_seeds(manifest, layer_id)

        out.mkdir(parents=True, exist_ok=True)
        ldir = out / f"l{layer_id}"
        bank_name = f"experts_layer_{layer_id:02d}.bin"
        bank_entry = _manifest_entry(manifest, bank_name)
        if bank_entry["bytes"] != bank_size:
            raise ExtractError(
                f"{bank_name}: bytes {bank_size} != manifest {bank_entry.get('bytes')}")
        bank_sha_expected = bank_entry.get("sha256")
        bank_final = ldir / bank_name
        reuse_bank = False
        if bank_final.is_file():
            actual_size = bank_final.stat().st_size
            actual_sha = _sha256_file(bank_final)
            if actual_size != bank_size or actual_sha.lower() != bank_sha_expected.lower():
                raise ExtractError(f"{bank_name}: corrupt existing bank, received bytes {actual_size}, expected {bank_size}; SHA-256 received {actual_sha}, expected {bank_sha_expected}")
            reuse_bank = True

        staging = Path(tempfile.mkdtemp(prefix=".extract-", dir=str(out)))
        bank_tmp = None
        try:
            # ---- download and verify the bank before publishing
            if not reuse_bank:
                bank_tmp = _download_streaming(
                    f"{root}/{bank_name}", bank_size, fetch, timeout,
                    total=bank_size, dest_dir=staging)
                if bank_sha_expected:
                    got = _sha256_file(bank_tmp)
                    if got.lower() != str(bank_sha_expected).lower():
                        raise ExtractError(
                            f"{bank_name}: SHA-256 received {got}, "
                            f"expected {bank_sha_expected}")
            # always check expert 0 using the production constant or injected value
            want0 = None
            if record0_sha256 and layer_id in record0_sha256:
                want0 = str(record0_sha256[layer_id]).lower()
            elif layer_id == 5 and record_bytes == 1582592 and num_experts == 512:
                want0 = RECORD0_SHA256_LAYER5
            elif layer_id == 7 and record_bytes == 1779200 and num_experts == 512:
                want0 = RECORD0_SHA256_LAYER7
            if want0 is not None:
                with open(bank_final if reuse_bank else bank_tmp, "rb") as f:
                    rec0 = f.read(record_bytes)
                if len(rec0) != record_bytes:
                    raise ExtractError(f"{bank_name}: short record 0")
                got0 = _sha256(rec0)
                if got0 != want0:
                    raise ExtractError(
                        f"layer {key}: record 0 hash received {got0}, "
                        f"expected {want0}")
            # ---- spine header with total size from the manifest
            hdr_bytes = read_range(f"{root}/spine.safetensors", 0, 8,
                                   fetch=fetch, timeout=timeout, total=spine_bytes)
            hdr_len = struct.unpack("<Q", hdr_bytes)[0]
            if hdr_len <= 0 or hdr_len > (1 << 30):
                raise ExtractError(f"implausible header length: {hdr_len}")
            header = json.loads(read_range(f"{root}/spine.safetensors", 8, hdr_len,
                                           fetch=fetch, timeout=timeout,
                                           total=spine_bytes))
            if not isinstance(header, dict):
                raise ExtractError("safetensors header must be a JSON object")
            data_base = 8 + hdr_len
            validated = _validate_block_header(header, layer_id, spec, spine_bytes, data_base)
            # ---- read all nine entries after validating the header
            tensor_entries = []
            for name, dtype, shape, off0, off1 in validated:
                data = read_range(f"{root}/spine.safetensors", data_base + off0, off1 - off0,
                                  fetch=fetch, timeout=timeout, total=spine_bytes)
                staged = staging / name
                _write_atomic(staged, data)
                tensor_entries.append({
                    "name": name, "dtype": dtype, "shape": shape,
                    "bytes": off1 - off0,
                    "byte_order": "little" if ITEMSIZE[dtype] > 1 else "not_applicable",
                    "spine_offsets": [off0, off1],
                    "spine_absolute_offsets": [data_base + off0, data_base + off1],
                    "file_offsets": [0, off1 - off0],
                    "sha256": _sha256(data), "file": name,
                })
            # ---- codebooks
            cb_info = None
            cb_body = None
            if with_codebooks:
                cb_body = _fetch_full(f"{root}/codebooks.pt", fetch, timeout)
                _check_manifest_entry(manifest, "codebooks.pt", len(cb_body), _sha256(cb_body))
                _write_atomic(staging / "codebooks.pt", cb_body)
                tables = _load_codebooks(cb_body, rate)
                cb_dir = staging / "codebooks"
                cb_dir.mkdir(parents=True, exist_ok=True)
                cb_info = {}
                for tname in (rate, "lm8"):
                    if tname not in tables:
                        raise ExtractError(f"codebooks.pt missing table {tname!r}")
                    raw = _f16_raw(tables[tname])
                    if len(raw) != 2 * CODEBOOK_SPECS[tname]:
                        raise ExtractError(
                            f"table {tname}: {len(raw) // 2} elements != {CODEBOOK_SPECS[tname]}")
                    path = cb_dir / f"{tname}.f16.bin"
                    _write_atomic(path, raw)
                    if path.read_bytes() != raw:
                        raise ExtractError(f"{tname}: table temporary file mismatch")
                    cb_info[tname] = {
                        "count": len(raw) // 2, "sha256": _sha256(raw),
                        "file": path.relative_to(staging).as_posix(), "dtype": "F16",
                        "shape": [len(raw) // 2], "bytes": len(raw),
                        "file_offsets": [0, len(raw)], "byte_order": "little"}
            # ---- check temporary files for size and hash before publishing
            for e in tensor_entries:
                p = staging / e["file"]
                if p.stat().st_size != e["bytes"] or _sha256_file(p) != e["sha256"]:
                    raise ExtractError(f"{e['name']}: temporary file mismatch after writing")
            if cb_body is not None:
                p = staging / "codebooks.pt"
                if _sha256_file(p) != _sha256(cb_body):
                    raise ExtractError("codebooks.pt: temporary file mismatch")
            # ---- stage all files before replacing the layer
            files = []
            if not reuse_bank:
                files.append((bank_tmp, bank_name))
            for e in tensor_entries:
                files.append((staging / e["file"], e["file"]))
            if cb_body is not None:
                files.append((staging / "codebooks.pt", "codebooks.pt"))
                for tname in (rate, "lm8"):
                    relative = Path("codebooks") / f"{tname}.f16.bin"
                    files.append((staging / relative, relative))
            for name, body in (("manifest.json", manifest_bytes), ("params.json", params_bytes)):
                _write_atomic(staging / name, body)
                if (staging / name).read_bytes() != body:
                    raise ExtractError(f"{name}: temporary file mismatch")
                files.append((staging / name, name))
            index = {
                "index_version": 1,
                "python_version": platform.python_version(),
                "torch_version": _torch_version(),
                "source_format": manifest.get("format"),
                "byte_order": "little",
                "spine_header_bytes": hdr_len, "spine_data_base": data_base,
                "layer": layer_id, "rate": rate, "record_bytes": record_bytes,
                "num_experts": num_experts, "bank_bytes": bank_size,
                "bank_sha256": bank_sha_expected,
                "bank_file": bank_name, "bank_reused": reuse_bank,
                "root": root, "revision": revision,
                "origin": root,
                "manifest_bytes": len(manifest_bytes),
                "manifest_sha256": _sha256(manifest_bytes),
                "params_bytes": len(params_bytes),
                "params_sha256": _sha256(params_bytes),
                "spine_bytes": spine_bytes, "spine_sha256": spine_sha,
                "spine_sha256_verified": False,
                "codebooks": cb_info,
                "codebooks_sha256": _sha256(cb_body) if cb_body is not None else None,
                "shapes": {e["name"]: e["shape"] for e in tensor_entries},
                "tensors": tensor_entries,
            }
            serialized = json.dumps(index, indent=2).encode()
            _write_atomic(staging / "index.json", serialized)
            if (staging / "index.json").read_bytes() != serialized:
                raise ExtractError("index.json: temporary file mismatch")
            files.append((staging / "index.json", "index.json"))
            _publish_layer(ldir, staging, files, bank_name, bank_sha_expected, bank_size)
            summaries[layer_id] = index
        except BaseException:
            if bank_tmp is not None:
                bank_tmp.unlink(missing_ok=True)
            shutil.rmtree(staging, ignore_errors=True)
            raise
        else:
            shutil.rmtree(staging, ignore_errors=True)
    return summaries


@contextmanager
def _publication_lock(layer):
    # The OS releases this lock even when the process exits abruptly.
    lock_path = layer.with_name(f".{layer.name}.lock")
    with lock_path.open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


def _previous_layer(layer):
    return layer.with_name(f".{layer.name}-previous")


def _journal(layer):
    return layer.with_name(f".{layer.name}.transaction")


def _recover_publication(layer):
    previous = _previous_layer(layer)
    journal = _journal(layer)
    if journal.is_symlink() or previous.is_symlink() or previous.is_junction():
        raise ExtractError(f"{previous}: unexpected link during recovery")
    if not previous.exists() and journal.exists():
        if (not layer.is_dir() or not journal.is_file()
                or journal.read_bytes() != str(layer.stat().st_ino).encode()):
            raise ExtractError(f"{journal}: unrecognized journal left untouched")
        journal.unlink()
    if previous.exists():
        if (not journal.is_file()
                or journal.read_bytes() != str(previous.stat().st_ino).encode()):
            raise ExtractError(f"{previous}: unrecognized backup left untouched")
        if layer.exists():
            shutil.rmtree(previous)
        else:
            os.replace(previous, layer)
        journal.unlink()


def _publish_layer(layer, staging, files, bank_name, bank_sha, bank_size):
    """Publish the complete directory and retain the previous version until commit."""
    candidate = staging / "candidate"
    previous = _previous_layer(layer)
    with _publication_lock(layer):
        _recover_publication(layer)
        if layer.exists():
            shutil.copytree(layer, candidate, copy_function=os.link, symlinks=True)
        else:
            candidate.mkdir()
        for source, relative in files:
            destination = candidate / relative
            if destination.parent.is_symlink() or destination.parent.is_junction():
                raise ExtractError(f"{destination.parent}: linked directory")
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(source, destination)
        bank = candidate / bank_name
        if (bank.stat().st_size != bank_size
                or _sha256_file(bank) != bank_sha.lower()):
            raise ExtractError(f"{bank_name}: bank changed before publication")

        try:
            if layer.exists():
                with _journal(layer).open("xb") as journal:
                    journal.write(str(layer.stat().st_ino).encode())
                os.replace(layer, previous)
            os.replace(candidate, layer)
        except BaseException:
            _recover_publication(layer)
            raise
        shutil.rmtree(previous, ignore_errors=True)
        if not previous.exists():
            _journal(layer).unlink(missing_ok=True)


def _load_codebooks(body, rate="rtr2"):
    import io
    import torch
    obj = torch.load(io.BytesIO(body), map_location="cpu", weights_only=True)
    if not isinstance(obj, dict):
        raise ExtractError("codebooks.pt must be a dictionary")
    for tname in (rate, "lm8"):
        expected = CODEBOOK_SPECS[tname]
        t = obj.get(tname)
        if t is None:
            raise ExtractError(f"codebooks.pt missing table {tname!r}")
        if t.dtype != torch.float16 or t.ndim != 1 or len(t) != expected:
            raise ExtractError(
                f"table {tname}: dtype {t.dtype}, shape {tuple(t.shape)}; "
                f"expected F16 1-D length {expected}")
    return obj


def _f16_raw(tensor):
    import torch
    if tensor.dtype != torch.float16:
        raise ExtractError(f"table dtype is not F16: {tensor.dtype}")
    return tensor.reshape(-1).view(torch.int16).contiguous().numpy().tobytes()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Extract the minimum data for one MoE layer")
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--layers", default="5")
    ap.add_argument("--out", default=None)
    ap.add_argument("--record0-sha256", default=None)
    args = ap.parse_args()
    rec0 = None
    if args.record0_sha256:
        rec0 = {}
        for part in args.record0_sha256.split(","):
            k, _, v = part.partition("=")
            rec0[int(k)] = v.strip()
    res = extract_layer(args.root, [int(x) for x in args.layers.split(",")],
                        out=args.out, record0_sha256=rec0)
    for lid, idx in res.items():
        print(f"layer {lid}: rate {idx['rate']} bank {idx['bank_bytes']} B "
              f"({len(idx['tensors'])} tensors)")
