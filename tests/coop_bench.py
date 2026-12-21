"""Vulkan single-expert grouped prefill trial, starting after H64."""
import json
import sys
import subprocess
import time
import numpy as np
from check_ldlq_gguf import ROOT, gguf
from vk_engine import Device

OUT = ROOT / 'build/coop'


def compile_trials():
    coop = ROOT / 'tests/coop_trellis.comp'
    base = OUT / 'scalar.comp'
    s = (ROOT.parent / 'llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/trellis2_id.comp').read_text()
    # This harness benchmarks the scalar fallback, without the decode variant.
    if '#ifdef TRELLIS2_VEC' in s:
        s = s[:s.index('#ifdef TRELLIS2_VEC')] + s[s.index('layout(local_size_x'):s.rindex('#ifdef TRELLIS2_VEC')] + s[s.index('shared float sums'):s.rindex('#endif')]
    common = coop.read_text()
    arena = common[common.index('layout(std430'):common.index('shared float16_t')]
    s = s[:s.index('layout(binding')] + arena + s[s.index('shared float sums'):]
    s = s[:s.index('    uint slot')] + '''    uint lane = gl_LocalInvocationID.x;
    uint out_id = gl_WorkGroupID.y * p.rows + row;
    uint input_base = p.src + gl_WorkGroupID.y * p.cols;
    uint expert = 0;
''' + s[s.index('    uint pairs'):]
    s = s.replace('packed[','w[').replace('y[out_id] = sums[0]', 'w[p.dst+out_id] = floatBitsToUint(sums[0])')
    for v in ['lo','hi']:
        s = s.replace(f'levels[{v}]',f'uintBitsToFloat(w[p.tableBase+{v}])')
    for v in ['col','col + 64']:
        s = s.replace(f'x[{v}]',f'uintBitsToFloat(w[{v}])')
    base.write_text(s)
    # 32 invocations each accumulate two independent columns before a
    # five-stage shuffle. Keep the FP32 addition tree of the 64-lane shader.
    sh = s.replace('#version 450', '''#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require''')
    sh = sh.replace('local_size_x = 64', 'local_size_x = 32')
    sh = sh.replace('shared float sums[64];', '')
    sh = sh.replace('uint lane = gl_LocalInvocationID.x;', '''if (gl_NumSubgroups != 1) return;
    uint lane = gl_SubgroupInvocationID;''')
    sh = sh[:sh.index('    float sum = 0.0;')] + '''    float a = 0.0, b = 0.0;
    for (uint i = 0; i < pairs; ++i) {
        a = dot_pair(a, base + i * 9, col + i * 128, bit, mask);
        b = dot_pair(b, base + i * 9, col + i * 128 + 32, bit + 64, 4095u);
    }
    float sum = a + b;
    for (uint stride = 16; stride > 0; stride >>= 1)
        sum += subgroupShuffleXor(sum, stride);
    if (lane == 0) w[p.dst+out_id] = floatBitsToUint(sum);
}
'''
    shuffle = OUT/'shuffle32.comp'
    shuffle.write_text(sh)
    for name, src in [('scalar',base), ('coop',coop), ('shuffle32',shuffle)]:
        dst = OUT / (name+'.spv')
        subprocess.run(['glslc','--target-env=vulkan1.3',src,'-o',dst],check=True)
        subprocess.run(['spirv-val','--target-env','vulkan1.3',dst],check=True)


def measure(device, matrix, levels, tokens, cols, rows):
    raw = matrix.reshape(-1,18)
    codes = ((raw[:,2:,None] >> np.arange(0,8,2,dtype='u1')) & 3).reshape(-1,64)
    states = np.lib.stride_tricks.sliding_window_view(np.pad(codes,((0,0),(5,0))),6,axis=1)
    weights = levels[states @ [1024,256,64,16,4,1]] * raw[:,:2].copy().view('<f2').astype('f8')
    x = np.random.default_rng(42).standard_normal((tokens,cols),dtype='f4')
    expected = x.astype('f8') @ weights.reshape(rows,cols).T
    half = x.astype('f2').astype('f8') @ weights.reshape(rows,cols).astype('f2').astype('f8').T
    perm = sum(((np.arange(4096) >> (2*i)) & 3) << (10-2*i) for i in range(6))
    payload = raw.tobytes()+levels[perm].tobytes()+x.tobytes()
    device.up[:len(payload)] = payload
    device.send(0,len(payload))
    device.flush()
    dst = len(payload)//4
    args = (dst-x.size,dst,raw.nbytes//4,cols,rows)
    results = {}
    trials = [('scalar',1),('shuffle32',1)]
    if tokens % 16 == 0:
        trials.append(('coop',16))
    exact = {}
    for name, tile in (trials[::-1] if '--reverse' in sys.argv else trials):
        def dispatch():
            device.run(name,rows//tile,tokens//tile,*args)
        device.up[:expected.size*4] = np.full(expected.shape,np.nan,'f4').tobytes()
        device.send(dst,expected.size*4)
        dispatch()
        y = device.read(dst,expected.size).reshape(expected.shape)
        if tile == 1:
            exact[name] = y.tobytes()
        def error(ref):
            return float(np.linalg.norm(y-ref)/np.linalg.norm(ref))
        print(name,rows,tokens,error(expected),error(half),flush=True)
        assert error(expected) < (1e-3 if tile==16 else 1e-5)
        if tile==16:
            assert error(half) < 1e-5
        samples = []
        for i in range(24):
            start = time.perf_counter_ns()
            for _ in range(8):
                dispatch()
            device.flush()
            if i>=4:
                samples.append((time.perf_counter_ns()-start)/8000)
        results[name] = dict(median_us=float(np.median(samples)),samples_us=samples,
                             relative_l2=error(expected),relative_l2_half=error(half))
    assert exact['scalar'] == exact['shuffle32']
    return results


if __name__ == '__main__':
    compile_trials()
    folder = ROOT/'build/trellis2-amd'
    entry = next(r for r in json.loads((folder/'trellis2-index.json').read_bytes()) if r['layer']==7)
    reader = gguf.GGUFReader(folder/entry['file'])
    data = {t.name:t.data for t in reader.tensors}
    levels = np.fromfile(ROOT/'results/runs/ldlq4096-x4-v1/layer7/tables.bin','<f4')
    device = Device([8<<20],'AMD Radeon RX 9070 XT',False,OUT/'bin/trial.dll')
    try:
        report = {}
        for step, cols, rows in [('up',768,4096),('down',4096,768)]:
            for tokens in (1,4,16,32,64):
                report[step+str(tokens)] = measure(device,data[f'blk.4.ffn_{step}_exps.weight'][0],
                                                   levels,tokens,cols,rows)
        (OUT/'results.json').write_text(json.dumps(report,indent=2))
    finally:
        device.close()
