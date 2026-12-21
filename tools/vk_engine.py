"""Batch-one Vulkan decoder for the original Nano 95B checkpoint."""
import ctypes as C
from contextlib import ExitStack
import json
import hashlib
from pathlib import Path
import math
import operator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STAGING = 64 << 20
PATTERN = 'M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-'
BLOCKS = [(i, ch, PATTERN[i+1:i+2]) for i, ch in enumerate(PATTERN) if ch in 'M*']
MOE = tuple(i for i,_,f in BLOCKS if f == 'E')
SCHEMA = '5ab1c956a9e6a2b379305c017b5530be43cb12bc3d299a4c2556db18bf572eba'
TABLE = 'a4d810349624e91043c122b622de8155baa6b96b10817ae0a71ada66c5da72d0'
TABLE3 = '7a545cd5118ac5ed4c784080d0efec63798fe3fd1c0581d07571a1f7f6f2aea0'


def check(err):
    if err:
        raise RuntimeError(err.decode(errors='replace'))


def _uint(value, bits=32):
    # ctypes silently reduces oversized integers modulo the ABI width.
    value = operator.index(value)
    if not 0 <= value < 1 << bits:
        raise ValueError(f'Outside uint{bits} range')
    return value


class Device:
    def __init__(self, sizes, gpu, debug, dll=None):
        sizes = tuple(_uint(n, 64) for n in sizes)
        if not 1 <= len(sizes) <= 9 or not gpu or '\0' in gpu:
            raise ValueError('Invalid Vulkan session')
        lib = self.lib = C.CDLL(str(dll or ROOT / 'build' / ('Debug' if debug else 'Release') / 'nano_vulkan.dll'))
        ptr, u, size, string = C.c_void_p, C.c_uint32, C.c_uint64, C.c_char_p
        lib.create_session.argtypes = [string, C.POINTER(size), u] + [C.POINTER(ptr)] * 3
        lib.dispatch_kernel.argtypes = [ptr, string, u, u, C.POINTER(u), u]
        lib.transfer_buffer.argtypes = [ptr, u, size, size, u]
        lib.flush_session.argtypes = lib.destroy_session.argtypes = [ptr]
        lib.destroy_session.restype = None
        for fn in (lib.create_session, lib.dispatch_kernel, lib.transfer_buffer, lib.flush_session):
            fn.restype = string
        self.handle, up, self.down = ptr(), ptr(), ptr()
        check(lib.create_session(gpu.encode(), (size * len(sizes))(*sizes), len(sizes),
                                 C.byref(self.handle), C.byref(up), C.byref(self.down)))
        self._up = memoryview((C.c_ubyte * STAGING).from_address(up.value)).cast('B')
        self.pending = False

    @property
    def up(self):
        if self.pending:
            self.flush()
        return self._up

    def close(self):
        self._up.release()
        self.lib.destroy_session(self.handle)
        self.handle = None

    def cancel(self):
        """Discard the current chain at a command boundary and retire the session."""
        cancel = self.lib.cancel_session
        cancel.argtypes = [C.c_void_p]
        cancel.restype = C.c_char_p
        check(cancel(self.handle))
        self.close()

    def run(self, shader, x, y, *args):
        if not shader or '\0' in shader or not 1 <= len(args) <= 32:
            raise ValueError('Invalid Vulkan dispatch')
        x, y = _uint(x), _uint(y)
        pc = (C.c_uint32 * len(args))(*map(_uint, args))
        check(self.lib.dispatch_kernel(self.handle, shader.encode(), x, y, pc, len(args)))

    def send(self, offset, length, bank=0):
        if self.pending:
            raise RuntimeError('Previous staging upload still pending')
        check(self.lib.transfer_buffer(self.handle, _uint(bank), _uint(offset)*4, _uint(length), 0))
        self.pending = bank == 0

    def flush(self):
        check(self.lib.flush_session(self.handle))
        self.pending = False

    def read(self, offset, count, dtype='<f4'):
        offset, count = _uint(offset), _uint(count)
        check(self.lib.transfer_buffer(self.handle, 0, offset*4, count*4, 1))
        self.pending = False
        return np.frombuffer(C.string_at(self.down.value, count*4), dtype)


def load_into(file, start, view):
    file.seek(start)
    if file.readinto(view) != len(view):
        raise EOFError(file.name)


def expand(raw):
    return (np.frombuffer(raw, '<u2').astype('<u4') << 16).tobytes()


class Engine(ExitStack):
    def __init__(self, model, gpu, capacity, rtr=False, debug=False, mxfp8=False):
        super().__init__()
        self.mxfp8, self.scaled = mxfp8, set()
        self.position, self.capacity = 0, capacity
        self.observer = None
        if not 1 <= capacity <= 8192:
            raise ValueError('context must be 1..8192')
        try:
            self.plan(Path(model), rtr)
            self.dev = Device([self.words*4, *self.sizes], gpu, debug)
            self.callback(self.dev.close)
            self.run = self.dev.run
            self.dev.up[:len(self.constants)] = self.constants
            self.dev.send(0, len(self.constants))
            self.dev.flush()
            for name, (bank, dst, _, _) in self.matrices.items():
                file, offset, length = self.files[name]
                for n in range(0, length, STAGING):
                    size = min(length-n, STAGING)
                    load_into(file, offset+n, self.dev.up[:size])
                    self.dev.send(dst+n//4, size, bank+1)
        except BaseException:
            self.close()
            raise

    def plan(self, model, rtr):
        params = json.loads((model/'params.json').read_text())
        if (hashlib.sha256(json.dumps(params,sort_keys=True).encode()).hexdigest() !=
                'a36e44c69e6df79e1f45bcee15cd132d3a7e3c8edb049fee8813a954af77d064'
                or params['hybrid_layer_pattern'] != PATTERN):
            raise ValueError('Unsupported architecture')
        schema = {}
        index = json.loads((model/'consolidated.safetensors.index.json').read_text())['weight_map']
        self.files, self.matrices, self.small, self.sizes = {}, {}, {}, [0]
        self.constants = bytearray()

        def constant(name, raw):
            if len(raw) % 4:
                raise ValueError(name)
            self.small[name] = len(self.constants)//4
            self.constants.extend(raw)

        def read(name):
            file, offset, length = self.files[name]
            buf = bytearray(length)
            load_into(file, offset, buf)
            return buf

        for shard in sorted(set(index.values())):
            if Path(shard).name != shard:
                raise ValueError(shard)
            file = self.enter_context((model/shard).open('rb', buffering=0))
            header = int.from_bytes(file.read(8), 'little')
            size = (model/shard).stat().st_size
            for key, desc in json.loads(file.read(header)).items():
                if key not in ('output.weight', 'tok_embeddings.weight', 'wide_residual_readout.read_logit',
                               'norm.weight') and not key.startswith('layers.'):
                    continue
                if key in schema or index.get(key) != shard:
                    raise ValueError(f'Incorrect shard for {key}')
                schema[key] = [desc['dtype'], desc['shape']]
                if key.endswith('.qscale_weight'):
                    self.scaled.add(key.removesuffix('.qscale_weight'))
                    continue
                a, b = desc['data_offsets']
                shape, dtype = desc['shape'], desc['dtype']
                if not (0 <= a < b <= size-header-8) or b-a != math.prod(shape)*{'U8':1,'BF16':2,'F32':4}[dtype]:
                    raise ValueError(key)
                self.files[key] = file, header+8+a, b-a
                if '.experts.' in key or key.endswith('_conv1d.weight') or key == 'tok_embeddings.weight':
                    continue
                if len(shape) == 2:
                    if dtype != 'BF16' or shape[1]%2:
                        raise ValueError(key)
                    if self.sizes[-1]+b-a > 1800 << 20:
                        self.sizes.append(0)
                    self.matrices[key] = len(self.sizes)-1, self.sizes[-1]//4, *shape
                    self.sizes[-1] += b-a
                else:
                    raw = read(key)
                    constant(key, raw if dtype == 'F32' or key.endswith('routed_expert_norm.weight') else expand(raw))
        # Kernels have fixed dimensions. Validate every tensor, including all 14336 experts.
        if hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest() != SCHEMA:
            raise ValueError('Wrong Nano text tensor names, shapes or dtypes')
        for i, kind, _ in BLOCKS:
            if kind == 'M':
                p = f'layers.{i}.attention.'
                constant(p+'conv', b''.join(expand(read(p+s+'_conv1d.weight')) for s in 'qkv'))
        self.overlay = {}
        self.q2_layers = set()
        if rtr:
            from rtr28 import inventory, verify
            if rtr not in (True, 'all'):
                raise ValueError('Unknown RTR mode')
            expected = {i for i,_,f in BLOCKS if f == 'E'} if rtr == 'all' else {5,7}
            banks = [entry for entry in inventory() if entry[0] in expected]
            if {entry[0] for entry in banks} != expected:
                raise ValueError('Incomplete RTR manifest')
            missing = [bank.name for _,bank,_,_,_ in banks if not bank.is_file()]
            if missing:
                raise FileNotFoundError(f'Missing {len(missing)} RTR banks, starting with {missing[0]}. Run tools/rtr28.py')
            for i, bank, bits, size, digest in banks:
                codes = 768*4096*bits//128
                words = codes*2+2048+384
                verify(bank,size,digest)
                path, tag = (('data/l5/codebooks/rtr2.f16.bin',TABLE) if bits <= 10
                             else ('refs/hf-pinned/rtr3.f16.bin',TABLE3))
                if tag not in self.small:
                    table = (ROOT/path).read_bytes()
                    if hashlib.sha256(table).hexdigest() != tag:
                        raise ValueError(path)
                    constant(tag, table)
                self.overlay[i] = self.enter_context(bank.open('rb',buffering=0)), words, codes, bits, self.small[tag]
            rotations = hashlib.sha256()
            for dim in (768,4096):
                folder = ROOT/'build/t4-verified/rotations'/f'{dim}_0'
                for part, count in zip(('A','B','signs'), (4096,(dim//64)**2,dim)):
                    raw = (folder/f'{part}.f32.bin').read_bytes()
                    rotations.update(raw)
                    if len(raw) != count*4:
                        raise ValueError(folder)
                    constant((dim, part), raw)
            if rotations.hexdigest() != 'a3c3dc2c475e5195b38352d30ebc497b3c9e76b679da1a9568a701f42bbcb508':
                raise ValueError('Unverified rotations')
        self.words = len(self.constants)//4
        def alloc(n):
            start = self.words
            self.words += n
            return start
        self.state = {}
        for i, kind, _ in BLOCKS:
            self.state[i] = ((alloc(3*16896), alloc(24*128*64)) if kind == 'M' else
                             (alloc(self.capacity*256), alloc(self.capacity*256), alloc(self.capacity*128)))
        self.streams = alloc(9216)
        self.x, self.update, self.short, self.shared, self.routed = [alloc(3072) for _ in range(5)]
        self.qkv, self.conv = alloc(16896), alloc(16896)
        self.decay, self.beta, self.gate, self.out = alloc(24), alloc(72), alloc(1536), alloc(4096)
        self.ik, self.iq, self.iw, self.indices, self.sort = alloc(3072), alloc(512), alloc(4), alloc(2048), alloc(16384)
        self.logits, self.ids, self.latent, self.mix, self.normal = alloc(262144), alloc(21), alloc(768), alloc(768), alloc(768)
        self.hidden, self.tmp, self.rotated = [alloc(40960) for _ in range(3)]
        self.rounded = alloc(40960)
        self.exout, self.records = alloc(7680), alloc(8355840)

    def linear(self, name, src, dst):
        bank, offset, rows, cols = self.matrices[name+'.weight']
        if self.mxfp8 and name in self.scaled:
            self.vec(3, src, self.rounded, n=32, groups=cols//32)
            src = self.rounded
        for base in range(0, rows, 32768):
            self.run('engine_linear', min(rows-base,32768), 1, bank, offset, src, dst, cols, base)

    def vec(self, op, src, dst, a=0, b=0, n=0, groups=1):
        self.run('engine_vec', groups, 1, op, src, dst, a, b, 0, n)

    def residual(self, p, write=False):
        if write:
            p += '_connection.writer.'
            self.vec(2, self.update, self.streams, self.small[p+'write_logit'],
                     self.small[p+'discount.retention_logit'], groups=24)
        else:
            self.vec(1, self.streams, self.x, self.small[p+'_connection.reader.read_logit'], self.small[p+'_norm.weight'])

    def recurrent(self, i, p):
        for name, dst in [('wq',self.qkv), ('wk',self.qkv+3072), ('wv',self.qkv+12288),
                          ('w_decay',self.decay), ('w_beta',self.beta), ('wo_gate',self.gate)]:
            self.linear(p+name, self.x, dst)
        window, state = self.state[i]
        for op, groups in enumerate((264,24)):
            self.run('engine_gdp', groups, 1, op, self.qkv, window, self.small[p+'conv'], self.conv,
                     self.decay, self.small[p+'decay.A_log'], self.small[p+'decay.dt_bias'], self.beta,
                     state, self.gate, self.small[p+'o_norm.weight'], self.out)

    def index(self, p, keys):
        row = keys + self.position*128
        self.linear(p+'wk', self.x, self.ik)
        self.vec(4, self.ik, row, self.small[p+'k_norm.weight'], self.small[p+'k_norm.bias'], 128)
        self.vec(3, row, row, n=128)
        if self.position < 2048:
            return
        self.vec(4, self.x, self.ik, self.small[p+'q_input_norm.weight'], self.small[p+'q_input_norm.bias'], 3072)
        self.linear(p+'wq_b', self.ik, self.iq)
        self.vec(3, self.iq, self.iq, n=128, groups=4)
        self.linear(p+'weights_proj', self.x, self.iw)
        select_keys(self.dev, self.iq, keys, self.iw, self.indices, self.position+1, self.sort)

    def attention(self, i, p):
        k, v, keys = self.state[i]
        self.linear(p+'wq', self.x, self.qkv)
        for name, cache in [('wk',k),('wv',v)]:
            dst = cache + self.position*256
            self.linear(p+name, self.x, dst)
            self.vec(3, dst, dst, n=128, groups=2)
        if self.capacity > 2048:
            self.index(p+'indexer.', keys)
        self.run('engine_attention', 16, 1, self.qkv, k, v, self.out, self.position+1, self.indices)

    def rotate(self, src, dim, batch):
        for step in (0,1):
            self.run('rotate', dim//64, batch, src, self.tmp, self.rotated,
                     *(self.small[dim,k] for k in ('A','B','signs')), 64, dim//64, step)
        return self.rotated

    def reset(self):
        """Clear recurrent and attention history, keeping all resident weights."""
        if not self.dev.handle or getattr(self,'failed',False):
            raise RuntimeError('Cannot reuse invalid decoder')
        self.failed=True
        start=min(offsets[0] for offsets in self.state.values())
        for offset in range(start,self.streams,STAGING//4):
            length=min(STAGING,4*(self.streams-offset))
            self.dev.up[:length]=bytes(length)
            self.dev.send(offset,length)
        self.dev.flush()
        self.position=0
        self.failed=False

    def use_h64(self, directory=ROOT/'build/h64'):
        if self.position or self.overlay or self.mxfp8:
            raise ValueError('H64 requires a fresh original FP32 session')
        info=json.loads((directory/'manifest.json').read_bytes())
        if (info['format']!='h64-v1' or info['revision']!='8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07'
                or [r['layer'] for r in info['banks']]!=list(MOE)):
            raise ValueError('Invalid H64 manifest')
        records={}
        with ExitStack() as opened:
            for entry in info['banks']:
                i=entry['layer']
                path=directory/f'layer{i}.bin'
                f=opened.enter_context(path.open('rb',buffering=0))
                if path.stat().st_size!=512*1769472 or hashlib.file_digest(f,'sha256').hexdigest()!=entry['sha256']:
                    raise ValueError(f'Invalid H64 bank {i}')
                records[i]=f,1769472//4,0,0,0
            self.enter_context(opened.pop_all())
        self.overlay.update(records)
        self.q2_layers.update(MOE)
        self.q2_h64=True

    def use_q2_layer5(self,rotate=False):
        if self.position or self.overlay or self.mxfp8:
            raise ValueError('Load the Q2 pilot on a fresh MXFP4 session')
        self.q2_h64=rotate
        name='layer5_h64' if rotate else 'layer5'
        bank=ROOT/'build/amd-q2'/(name+'.bin')
        info=json.loads((ROOT/'results/amd-q2'/(name+'.json')).read_bytes())
        with bank.open('rb') as f:
            if bank.stat().st_size != 512*1769472 or hashlib.file_digest(f,'sha256').hexdigest()!=info['sha256']:
                raise ValueError('Invalid Q2 bank')
        self.overlay[5]=self.enter_context(bank.open('rb',buffering=0)),1769472//4,0,0,0
        self.q2_layers.add(5)

    def experts(self, i, p):
        route = self.dev.read(self.ids, 21)
        ids = route[:10].view('<u4').tolist()
        if len(set(ids)) != 10 or max(ids) >= 512 or not np.isfinite(route[10:]).all() or route[20] < 0:
            raise ValueError(ids)
        if self.observer is not None:
            self.observer(i, ids, route[10:20])
        cursor = 0
        words, codes, bits, table = 835584, 0, 0, 0
        for expert in ids:
            if i in self.overlay:
                file, words, codes, bits, table = self.overlay[i]
                load_into(file, expert*words*4, self.dev.up[cursor:cursor+words*4])
                cursor += words*4
            else:
                for name, length in [('w1.weight',1572864),('w1.weight_scale',98304),
                                     ('w2.weight',1572864),('w2.weight_scale',98304)]:
                    file, offset, size = self.files[f'{p}experts.{expert}.{name}']
                    if size != length:
                        raise ValueError(name)
                    load_into(file, offset, self.dev.up[cursor:cursor+size])
                    cursor += size
        self.dev.send(self.records, cursor)
        for step, src, dst, cols, rows, count in [(0,self.latent,self.hidden,768,4096,1),
                                                   (1,self.hidden,self.exout,4096,768,10)]:
            if bits:
                src = self.rotate(src, cols, count)
            elif self.mxfp8:
                self.vec(3, src, self.rounded, n=32, groups=cols*count//32)
                src = self.rounded
            if i in self.q2_layers:
                if self.q2_h64:
                    self.run('engine_h64',cols//64,count,src,self.rotated,cols)
                    src=self.rotated
                self.run('engine_q2',rows,10,self.records,src,dst,step,words)
            else:
                self.run('engine_expert', rows, 10, self.records, src, dst, step, words, codes, bits, table)
            if not step:
                self.run('activate', 640, 1, self.hidden, self.hidden, 40960, 0)
        self.finish_experts(p)

    def finish_experts(self,p):
        self.run('combine', 6, 1, 0, self.exout, self.ids+10, self.mix, 0)
        self.run('combine', 1, 1, 1, self.mix, self.small[p+'routed_expert_norm.weight'], self.normal, 0)
        self.linear(p+'routed_expert_up_proj', self.normal, self.routed)
        self.run('combine', 24, 1, 2, self.routed, self.shared, self.update, 0)

    def step(self, token, dump=None, head=True):
        if not self.dev.handle or getattr(self, 'failed', False):
            raise RuntimeError('Session closed or incomplete step. Create a fresh decoder.')
        if self.position >= self.capacity or not 0 <= token < 262144:
            raise ValueError('Invalid token or context exhausted')
        # A partial step has already modified recurrent buffers and cannot be retried.
        self.failed = True
        result = self._advance(token, dump, head)
        self.failed = False
        return result

    def block(self,i,kind,ffn):
        p = f'layers.{i}.'
        self.residual(p+'attention')
        if ffn == 'E':
            self.vec(1, self.streams, self.short, self.small[p+'shortcut_moe_reader.read_logit'],
                     self.small[p+'shortcut_moe_pre_norm.weight'])
            self.linear(p+'gate', self.short, self.logits)
            self.run('router', 1, 1, self.logits, self.small[p+'router_biases'], self.ids, self.ids+10, self.ids+20)
            self.linear(p+'routed_expert_down_proj', self.short, self.latent)
        mixer = self.recurrent if kind == 'M' else self.attention
        mixer(i, p+'attention.')
        self.linear(p+'attention.wo', self.out, self.update)
        self.residual(p+'attention', True)
        if ffn in ('E','-'):
            fp = p if ffn == 'E' else f'layers.{i+1}.'
            self.residual(fp+'ffn')
            prefix = fp+('shared_experts.' if ffn == 'E' else 'ffn.ffn.')
            width = 4096 if ffn == 'E' else 12288
            self.linear(prefix+'w1', self.x, self.hidden)
            self.run('activate', width//64, 1, self.hidden, self.hidden, width, 0)
            self.linear(prefix+'w2', self.hidden, self.shared if ffn == 'E' else self.update)
            if ffn == 'E':
                self.experts(i,p)
            self.residual(fp+'ffn', True)

    def _advance(self, token, dump, head):
        if dump is not None:
            directory = Path(dump)/str(self.position)
            directory.mkdir(parents=True, exist_ok=True)
        file, offset, _ = self.files['tok_embeddings.weight']
        file.seek(offset+int(token)*6144)
        self.dev.up[:12288] = expand(file.read(6144))
        self.dev.send(self.x, 12288)
        self.vec(0, self.x, self.streams, groups=24)
        for i, kind, ffn in BLOCKS:
            self.block(i,kind,ffn)
            if dump is not None:
                self.dev.read(self.streams, 9216).tofile(directory/f'block{i}.f32')
        self.position += 1
        if not head and dump is None:
            self.dev.flush()
            return None
        self.vec(1, self.streams, self.x, self.small['wide_residual_readout.read_logit'], self.small['norm.weight'])
        self.linear('output', self.x, self.logits)
        result = self.dev.read(self.logits, 262144)
        if not np.isfinite(result).all():
            raise FloatingPointError('Non-finite logits')
        if dump is not None:
            result.tofile(directory/'logits.f32')
        return result


def select_keys(dev, q, keys, weights, indices, n, scratch):
    bits = (n-1).bit_length()
    padded = 1 << bits
    def dispatch(op, groups):
        dev.run('engine_index', groups, 1, op, q, keys, weights, indices, n, scratch)
    dispatch(0,n)
    dispatch(1,padded//128)
    for k in range(8,bits+1):
        for j in range(k-1,6,-1):
            dispatch((k<<8)|j,padded//256)
        dispatch(k<<8,padded//128)
