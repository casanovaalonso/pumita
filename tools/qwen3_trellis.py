"""Build the Qwen3-8B resident decode fixture from BF16 FFNs and a matching Q8 GGUF."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
from vk_engine import Device, ROOT

# Direct pilot commands retain their defaults. CTest supplies the isolated paths.
LLAMA_SOURCE = Path(os.environ.get("QWEN_LLAMA_SOURCE", ROOT.parent / "llama.cpp")).resolve()
LLAMA_BUILD = Path(os.environ.get("QWEN_LLAMA_BUILD", ROOT / "build/amd-fork")).resolve()
_gguf_init = LLAMA_SOURCE / "gguf-py/gguf/__init__.py"
if not _gguf_init.is_file():
    raise ImportError(f"QWEN_LLAMA_SOURCE is missing {_gguf_init}")
sys.path.insert(0, str(LLAMA_SOURCE / "gguf-py"))
import gguf
if Path(gguf.__file__).resolve() != _gguf_init.resolve():
    raise ImportError(f"gguf loaded from {gguf.__file__}, expected {_gguf_init}")


def levels():
    table = LLAMA_SOURCE / "ggml/src/trellis2-table.inc"
    data = table.read_text().split('\n',1)[1].replace('f','').strip().rstrip(',')
    values = np.fromstring(data, sep=',', dtype='<f4')
    assert values.size == 4096
    return values


def encode(device, weights):
    rows, cols = weights.shape
    if cols not in (4096, 12288) or weights.dtype != np.float32:
        raise ValueError('Expected Qwen3-8B FP32 FFN')
    result = np.empty((rows,cols//64*18), dtype='u1')
    step = (4 << 20)//cols
    for start in range(0, rows, step):
        x = np.ascontiguousarray(weights[start:start+step])
        n = x.size//64
        device.up[:x.nbytes] = memoryview(x).cast('B')
        device.send(4096, x.nbytes)
        device.run('engine_h64',cols//64,len(x),4096,4096+x.size,cols)
        device.run('trellis_encode',(n+63)//64,1,4096+x.size,4096,0,n,0)
        raw = device.read(4096,5*n,'<u4').view('u1').reshape(n,20)
        blocks = result[start:start+step].reshape(n,18)
        blocks[:,:2] = raw[:,:2]
        blocks[:,2:] = raw[:,4:]
    return result


def init_device(gpu="auto", *, dll=None):
    from quant_amd.device import BANK_BYTES
    dev = Device([BANK_BYTES],gpu,False,dll=dll or os.environ.get("QWEN_NANO_DLL"))
    dev.up[:16384] = levels().tobytes()
    dev.send(0,16384)
    dev.flush()
    return dev


def encode_q2k(weights):
    """Stock llama.cpp Q2_K control with the same tensor selection and BF16 input."""
    lib = C.CDLL(str(LLAMA_BUILD / "bin/ggml-base.dll"))
    quantize = lib.ggml_quantize_chunk
    quantize.argtypes = [C.c_int,C.c_void_p,C.c_void_p,C.c_int64,C.c_int64,C.c_int64,C.c_void_p]
    quantize.restype = C.c_size_t
    rows,cols = weights.shape
    result = np.empty((rows,cols//256*84),dtype='u1')
    def chunk(start):
        x = np.ascontiguousarray(weights[start:start+128])
        y = result[start:start+128]
        size = quantize(gguf.GGMLQuantizationType.Q2_K,x.ctypes.data,y.ctypes.data,0,len(x),cols,None)
        if size != y.nbytes:
            raise RuntimeError('Q2_K encoding failed')
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(chunk,range(0,rows,128)))
    return result


def convert(folder, source, output, q2k=False, ldlq=None, viterbi=False):
    import torch
    from safetensors import safe_open
    torch.set_num_threads(4)
    if viterbi and not ldlq:
        raise ValueError('--viterbi requires --ldlq')
    index = json.loads((folder/'model.safetensors.index.json').read_text())['weight_map']
    reader = gguf.GGUFReader(source)
    if reader.fields['general.architecture'].contents() != 'qwen3' or output.exists():
        raise ValueError('Expected Qwen3 and a fresh output path')
    tmp = output.with_suffix('.gguf.partial')
    writer = gguf.GGUFWriter(tmp,'qwen3')
    for key,field in reader.fields.items():
        if key.startswith('GGUF.') or key in ('general.architecture','general.file_type'):
            continue
        subtype = field.types[-1] if field.types[0] == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(key,field.contents(),field.types[0],sub_type=subtype)
    kind = gguf.GGMLQuantizationType.Q2_K if q2k else gguf.GGMLQuantizationType.TRELLIS2
    if ldlq:
        from qwen3_ldlq import Sweep
        sweep = Sweep(ldlq, levels(), exact=viterbi)
    writer.add_string('trellis.encoder','ggml-q2_k' if q2k else
                      'h64-viterbi-ldlq' if viterbi else
                      'h64-beam4-ldlq' if ldlq else 'h64-beam4-weight-only')
    targets = {}
    for t in reader.tensors:
        match = re.fullmatch(r'blk\.(\d+)\.ffn_(gate|up|down)\.weight',t.name)
        if not match:
            writer.add_tensor_info(t.name,t.data.shape,t.data.dtype,t.data.nbytes,t.tensor_type)
            continue
        layer,proj = match.groups()
        key = f'model.layers.{layer}.mlp.{proj}_proj.weight'
        cols,rows = map(int,t.shape)
        assert t.tensor_type == gguf.GGMLQuantizationType.Q8_0 and {rows,cols} == {4096,12288}
        targets[t.name] = (key,rows,cols)
        block, size = gguf.GGML_QUANT_SIZES[kind]
        width = cols//block*size
        writer.add_tensor_info(t.name,(rows,width),np.dtype('u1'),rows*width,kind)
    assert len(targets) == 108
    dev = None if q2k else init_device()
    try:
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        start = time.monotonic()
        for t in reader.tensors:
            if t.name not in targets:
                writer.write_tensor_data(t.data)
                continue
            key,rows,cols = targets[t.name]
            with safe_open(folder/index[key],framework='pt',device='cpu') as sf:
                weight = sf.get_tensor(key)
                assert weight.shape == (rows,cols) and weight.dtype == torch.bfloat16
                x = weight.float().numpy()
                if ldlq:
                    packed = sweep.encode(dev,key,x)
                else:
                    packed = encode_q2k(x) if q2k else encode(dev,x)
                writer.write_tensor_data(packed)
            print(t.name, round(time.monotonic()-start,2),flush=True)
    finally:
        if dev:
            dev.close()
        writer.close()
    tmp.rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--q2k',action='store_true')
    group.add_argument('--ldlq',type=Path,help='Rotated input moments from qwen3_calibrate.py')
    parser.add_argument('--viterbi',action='store_true',help='Exact path at each beam-fitted FP16 scale')
    for name in ('folder','source','output'):
        parser.add_argument(name,type=Path)
    convert(**vars(parser.parse_args()))
