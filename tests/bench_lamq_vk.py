"""Compare our two Vulkan paths. This does not benchmark the CUDA implementation."""
import hashlib
import json
from pathlib import Path
import sys
import time
import subprocess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from vk_engine import Device
from capture28 import GPU
from ldlq_runtime import RUN, RECORD
from ldlq_checks import parity
from rtr28 import inventory


def variants():
    folder = ROOT/'build/audit-lamq'
    folder.mkdir(exist_ok=True)
    original = (ROOT/'shaders/engine_ldlq.comp').read_text()
    for lanes in (64,128,256):
        for subgroup in (False,True):
            name = f"t{lanes}_{int(subgroup)}"
            source = original.replace("128",str(lanes)).replace("col+=2048",f"col+={16*lanes}")
            source = source.replace("uint j=64;",f"uint j={lanes//2};")
            if subgroup:
                source = source.replace("#version 450","#version 450\n#extension GL_KHR_shader_subgroup_arithmetic : require")
                source = source[:source.index("    partial[i]=s;")] + """
    float part = subgroupAdd(s);
    if(subgroupElect()) partial[gl_SubgroupID] = part;
    barrier();
    if(i==0) {
        float total = 0.;
        for(uint k=0;k<gl_NumSubgroups;++k) total += partial[k];
        w[p.dst+slot*(p.second!=0?768:4096)+row]=floatBitsToUint(total);
    }
}
"""
            src, dst = folder/(name+'.comp'),folder/(name+'.spv')
            src.write_text(source)
            subprocess.run(['glslc','--target-env=vulkan1.3',src,'-o',dst],check=True)
            subprocess.run(['spirv-val','--target-env','vulkan1.3',dst],check=True)
            yield 'audit-lamq/'+name
        # Reverse the order of the 64 two-bit symbols, not the bits inside a symbol.
        # A complete state then fits in a directly addressable window, as in RTR.
        name = f"window{lanes}"
        source = original.replace("128",str(lanes)).replace("uint j=64;",f"uint j={lanes//2};")
        source = source[:source.index("    for(uint col=")] + """
    for(uint col=i;col<cols;col+=gl_WorkGroupSize.x) {
        uint idx = row*cols+col, group = idx/64u;
        uint pos = 126u - (idx%64u)*2u;
        uint word = group*4u + pos/32u, shift = pos%32u;
        uint state = w[base+word] >> shift;
        if(shift>20u && word%4u!=3u) state |= w[base+word+1u] << (32u-shift);
        float level = uintBitsToFloat(w[p.tableBase+(state&4095u)]);
        float scale = unpackHalf2x16(w[base+196608u+group/2u])[group%2u];
        s += level * scale * uintBitsToFloat(w[inputOff+col]);
    }
""" + source[source.index("    partial[i]=s;"):]
        src, dst = folder/(name+'.comp'),folder/(name+'.spv')
        src.write_text(source)
        subprocess.run(['glslc','--target-env=vulkan1.3',src,'-o',dst],check=True)
        subprocess.run(['spirv-val','--target-env','vulkan1.3',dst],check=True)
        yield 'audit-lamq/'+name


def reverse_groups(blob):
    data = np.frombuffer(blob,'u1').copy().reshape(-1,RECORD//2)
    codes = data[:, :768*4096//4].reshape(len(data),-1,16)
    ids = np.arange(256,dtype='u1')
    lut = ((ids&3)<<6) | ((ids&12)<<2) | ((ids&48)>>2) | (ids>>6)
    codes[:] = lut[codes[:,:,::-1]]
    return data.tobytes()


def check_outputs(raw, latent, snapshots):
    import torch
    from types import SimpleNamespace
    from unittest.mock import patch
    from amd_q2 import rotate
    import p2
    sys.path.insert(0, str(ROOT/'build/lookatmyquant-audit'))
    with patch.object(torch.cuda, 'is_available', return_value=False):
        from runtime_cuda.mistral5.triton_kernels import _reference
    torch.set_num_threads(2)
    config = SimpleNamespace(latent=768, expert_hidden=4096, mx_activations=False, clamp=16)
    x = torch.from_numpy(latent.copy()).reshape(1,1,768)
    table = torch.from_numpy(np.fromfile(ROOT/'data/l5/codebooks/rtr2.f16.bin','<f2'))
    records = torch.frombuffer(bytearray(raw[0]),dtype=torch.uint8).reshape(10,-1)
    ref = _reference(x,torch.arange(10).reshape(1,1,10),config,None,records,'rtr2p25',table)
    table = torch.from_numpy(np.fromfile(RUN/'layer7/tables.bin','<f4'))
    outputs = []
    for i in range(10):
        blob = raw[1][i*RECORD:(i+1)*RECORD]
        a = p2.decode(blob[:RECORD//2],4096,768,table)
        b = p2.decode(blob[RECORD//2:],768,4096,table)
        h = rotate(x.reshape(1,-1)) @ a.T
        h = (16*torch.tanh(h/16)).relu().square()
        outputs.append(rotate(h) @ b.T)
    checks = []
    for actual, expected in zip(snapshots,(ref,torch.cat(outputs))):
        y = expected.numpy().ravel()
        diff = actual - y
        result = dict(relative_l2=float(np.linalg.norm(diff)/np.linalg.norm(y)),
                      max_abs=float(np.max(np.abs(diff))))
        print(result,flush=True)
        assert result['relative_l2'] < 1e-4
        checks.append(result)
    return checks


def main():
    report = dict(gpu=GPU, parity=parity([7]))
    token = int(sys.argv[sys.argv.index('--token')+1]) if '--token' in sys.argv else 100
    trace = sorted((ROOT/'build/scale/traces').glob('*/7.npz'))[0]
    with np.load(trace) as z:
        ids = z['ids'][0, token].tolist()
        latent = z['z'][0, token]
    report.update(trace=str(trace.relative_to(ROOT)), token=token, ids=ids)
    d = Device([64 << 20], GPU, False)
    end = 0

    def put(blob):
        nonlocal end
        start = end
        d.up[:len(blob)] = blob
        d.send(start, len(blob))
        end += len(blob)//4
        return start

    def gather(bank, stride):
        with bank.open('rb') as f:
            chunks = []
            for expert in ids:
                f.seek(expert * stride)
                chunks.append(f.read(stride))
        return b''.join(chunks)

    try:
        _, path, bits, size, _ = next(t for t in inventory() if t[0] == 7)
        raw = [gather(path, size//512), gather(RUN/'layer7/experts.bin', RECORD)]
        base = list(map(put, raw))
        tables = [put((ROOT/'data/l5/codebooks/rtr2.f16.bin').read_bytes()),
                  put((RUN/'layer7/tables.bin').read_bytes())]
        rot = {n: [put((ROOT/f'build/t4-verified/rotations/{n}_0/{k}.f32.bin').read_bytes())
                   for k in ('A','B','signs')] for n in (768,4096)}
        x = put(latent.tobytes())
        d.flush()
        tmp, z, hidden, out = [end + i*40960 for i in range(4)]
        assert (out+7680)*4 <= 64 << 20

        def rotate(which, step):
            src, cols, count = (hidden,4096,10) if step else (x,768,1)
            if which:
                d.run('engine_h64',cols//64,count,src,z,cols)
            else:
                for k in (0,1):
                    d.run('rotate',cols//64,count,src,tmp,z,*rot[cols],64,cols//64,k)

        shader = 'engine_ldlq'
        def project(which, step):
            addr = reversed_base if which and shader.startswith('audit-lamq/window') else base[which]
            args = ((768 if step else 4096),10,addr,z,out if step else hidden,step,len(raw[which])//40)
            if which:
                d.run(shader,*args,tables[1],0)
            else:
                d.run('engine_expert',*args,768*4096*bits//128,bits,tables[0])

        def chain(which):
            rotate(which,0)
            project(which,0)
            d.run('activate',640,1,hidden,hidden,40960,0)
            rotate(which,1)
            project(which,1)

        def run(which, mode, repeat):
            if mode in ('w1','w2'):
                rotate(which,0)
                if mode == 'w2':
                    project(which,0)
                    d.run('activate',640,1,hidden,hidden,40960,0)
                    rotate(which,1)
                d.flush()
            if mode == 'upload_chain':
                window = which and shader.startswith('audit-lamq/window')
                d.up[:len(raw[which])] = flipped if window else raw[which]
            start = time.perf_counter_ns()
            for _ in range(repeat):
                if mode == 'upload_chain':
                    d.send(reversed_base if window else base[which],len(raw[which]))
                if mode in ('w1','w2'):
                    project(which,int(mode=='w2'))
                else:
                    chain(which)
            d.flush()
            return (time.perf_counter_ns()-start)/1000/repeat

        results = {}
        snapshots = []
        for which in (0,1):
            chain(which)
            snapshots.append(d.read(out,7680))
            assert np.isfinite(snapshots[-1]).all()
        for mode in ('w1','w2','chain','upload_chain'):
            repeat = 1 if mode == 'upload_chain' else 16
            times = [[],[]]
            for i in range(12):
                for which in (0,1,1,0):
                    us = run(which,mode,repeat)
                    if i >= 2:
                        times[which].append(us)
            results[mode] = [dict(median_us=float(np.median(t)),p10_p90_us=np.percentile(t,[10,90]).tolist(),
                                  samples_us=t) for t in times]
            print(mode, [round(r['median_us'],2) for r in results[mode]],flush=True)
        for which in (0,1):
            chain(which)
            np.testing.assert_array_equal(snapshots[which],d.read(out,7680))
        report.update(order=['RTR2p25','LDLQ'], bytes=list(map(len,raw)), results=results)
        report['outputs_vs_cpu'] = check_outputs(raw,latent,snapshots)
        if '--sweep' in sys.argv:
            end = out + 7680
            flipped = reverse_groups(raw[1])
            assert flipped != raw[1] and reverse_groups(flipped) == raw[1]
            reversed_base = put(flipped)
            assert end*4 < 64 << 20
            d.flush()
            names = ['engine_ldlq',*variants()]
            sweep = {}
            for shader in names:
                chain(1)
                y = d.read(out,7680)
                err = float(np.linalg.norm(y-snapshots[1])/np.linalg.norm(snapshots[1]))
                assert err < 1e-5, (shader, err)
                sweep[shader] = dict(rel_l2_vs_original=err)
            for mode in ('w1','w2','chain','upload_chain'):
                for shader in names:
                    sweep[shader][mode] = []
                for i in range(10):
                    for shader in names+names[::-1]:
                        t = run(1,mode,1 if mode == 'upload_chain' else 16)
                        if i >= 2:
                            sweep[shader][mode].append(t)
            for name, row in sweep.items():
                print(name,[round(float(np.median(row[k])),2) for k in ('w1','w2','chain','upload_chain')],row['rel_l2_vs_original'])
            report['sweep_us'] = sweep
        report['spv_sha256'] = {name:hashlib.sha256((ROOT/f'build/{name}.spv').read_bytes()).hexdigest()
                                 for name in ('engine_expert','engine_ldlq','rotate','engine_h64','activate')}
        (ROOT/f'build/audit-lamq-vk-{token}.json').write_text(json.dumps(report,indent=2))
    finally:
        d.close()


if __name__ == '__main__':
    main()

