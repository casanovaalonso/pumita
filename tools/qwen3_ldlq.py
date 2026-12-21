"""64-column LDLQ with Vulkan beam projection, compatible with the dense T2 reader."""
import numpy as np
import torch
from amd_q2 import rotate


def factor(gram, damping=.05):
    # Same right-to-left factor convention as p2._block_ldl.
    h = gram.astype('f8')
    n = len(h)
    ridge = h.diagonal().mean()*damping
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError('Invalid calibration energy')
    h.flat[::n+1] += ridge
    chol = np.linalg.cholesky(h)
    del h
    blocks = n//64
    ii = np.arange(blocks)
    b = chol.reshape(blocks,64,blocks,64)[ii,:,ii,:]
    d = (b*b).sum(-1)
    diag = (d/d.mean(-1,keepdims=True)).astype('f4')
    lower = torch.from_numpy(chol.astype('f4')).to('cuda')
    inv = torch.from_numpy(np.linalg.inv(b).astype('f4')).to('cuda')
    lower = torch.bmm(lower.view(n,blocks,64).transpose(0,1),inv)
    return lower,diag


def viterbi(dev, x, diagonal, scales):
    """Global minimum over paths for each fixed FP16 scale, zero start, free end."""
    x = np.ascontiguousarray(x,dtype='<f4')
    diagonal = np.ascontiguousarray(diagonal,dtype='<f4')
    scales = np.asarray(scales,dtype='<f2').reshape(-1)
    if (x.shape != (len(scales),64) or diagonal.shape != (64,) or
            not all(np.isfinite(v).all() for v in (x,diagonal,scales)) or
            (diagonal < 0).any() or (scales < 0).any()):
        raise ValueError('Invalid Viterbi block, cost or scale')
    packed = np.empty((len(x),18),dtype='u1')
    for start in range(0,len(x),4096):
        tile = x[start:start+4096]
        n = len(tile)
        half = scales[start:start+n].view('<u2').astype('<u4')
        dev.up[:256] = diagonal.tobytes()
        dev.up[256:256+tile.nbytes] = memoryview(tile).cast('B')
        end = 256+tile.nbytes+half.nbytes
        dev.up[end-half.nbytes:end] = half.tobytes()
        dev.send(4096,end)
        dst = 4160+tile.size+n
        dev.run('trellis_viterbi',n,1,4160,dst,0,4096,4160+tile.size)
        raw = dev.read(dst,5*n,'<u4').view('u1').reshape(n,20)
        packed[start:start+n,:2] = raw[:,:2]
        packed[start:start+n,2:] = raw[:,4:]
    return packed


def project(dev, target, diagonal, table, *, exact=False):
    rows = len(target)
    x = target.contiguous().cpu().numpy()
    dev.up[:256] = diagonal.tobytes()
    dev.up[256:256+x.nbytes] = memoryview(x).cast('B')
    dev.send(4096,256+x.nbytes)
    out = 4160+x.size
    dev.run('trellis_encode',(rows+63)//64,1,4160,out,0,rows,4096)
    raw = dev.read(out,5*rows,'<u4').reshape(rows,5)
    packed = raw.view('u1')[:,2:].copy()
    packed[:,:2] = raw.view('u1')[:,:2]
    if exact:
        packed = viterbi(dev,x,diagonal,packed[:,:2].copy().view('<f2'))
    # Form each of the 64 12-bit state windows, starting from state 0.
    return packed, unpack(packed,table)


def unpack(packed,table):
    words = torch.from_numpy(packed[:,2:].copy().view('<u4').astype('i8')).to('cuda')
    shifts = torch.arange(0,32,2,device='cuda')
    codes = ((words[:,:,None] >> shifts)&3).reshape(len(packed),64)
    states = codes
    for i in (1,2,4):
        states = (states | torch.nn.functional.pad(states[:,:-i],(i,0)) << (2*i)) & 4095
    scale = torch.from_numpy(packed[:,:2].copy().view('<f2').astype('f4')).to('cuda')
    return table[states]*scale


def refit_scales(weight, quant, gram, iterations=10):
    """Solve each row's regularized least squares for multiplicative group gains."""
    rows = len(weight)
    def reduce(x):
        return x.reshape(rows,-1,64).sum(-1)
    def expand(gain):
        return (quant.view(rows,-1,64)*gain[:,:,None]).reshape_as(weight)
    error = weight-quant
    initial = error@gram
    before = (error*initial).sum(-1)
    residual = reduce(initial*quant)
    inv = reduce(quant.square()*gram.diagonal()).clamp_min(1e-20).reciprocal()
    direction = residual*inv
    rz = (residual*direction).sum(-1,keepdim=True)
    gain = torch.ones_like(direction)
    for _ in range(iterations):
        product = reduce((expand(direction)@gram)*quant)
        alpha = rz/(direction*product).sum(-1,keepdim=True).clamp_min(1e-20)
        gain += alpha*direction
        residual -= alpha*product
        z = residual*inv
        new_rz = (residual*z).sum(-1,keepdim=True)
        direction = z + direction*(new_rz/rz.clamp_min(1e-20))
        rz = new_rz
    return gain,before


@torch.no_grad()
def refit(weights, packed, gram, table):
    """Keep the original FP16 scale vector for any row that fails the objective."""
    result = packed.copy().reshape(len(weights),-1,18)
    before = after = 0.
    for start in range(0,len(weights),1024):
        part = result[start:start+1024]
        blocks = part.reshape(-1,18)
        w = rotate(torch.from_numpy(weights[start:start+len(part)]).to('cuda'))
        q = unpack(blocks,table).reshape_as(w)
        gain,old = refit_scales(w,q,gram)
        original = part[:,:,:2].copy()
        scales = torch.from_numpy(original.view('<f2').reshape(gain.shape)).to('cuda')
        proposed = (scales*gain).clamp(0,65504).half().cpu().numpy()
        part[:,:,:2] = proposed.view('u1').reshape(original.shape)
        e = w-unpack(blocks,table).reshape_as(w)
        new = ((e@gram)*e).sum(-1)
        accept = new < old
        reject = (~accept).cpu().numpy()
        part[reject,:,:2] = original[reject]
        before += old.sum().item()
        after += torch.where(accept,new,old).sum().item()
    return result.reshape(packed.shape),after/before


class Sweep:
    def __init__(self, directory, table, *, exact=False):
        self.exact = exact
        self.directory = directory
        self.table = torch.from_numpy(table).to('cuda')
        self.path = None

    @torch.no_grad()
    def encode(self, dev, key, weights):
        layer = key.split('.')[2]
        side = 'down' if '.down_proj.' in key else 'up'
        path = self.directory/f'{layer}-{side}.npy'
        if path != self.path:
            self.lower,self.diag = factor(np.load(path,mmap_mode='r'))
            self.path = path
        return encode_rows(dev,weights,self.table,self.lower,self.diag,exact=self.exact)


@torch.no_grad()
def encode_rows(dev,weights,table,lower,diag,*,exact=False):
    """Same LDLQ projection for dense rows and stacked rows from routed experts."""
    rows,cols = weights.shape
    if not 0 < rows <= 65536 or cols%64 or lower.shape != (cols//64,cols,64):
        raise ValueError('Incompatible projection shape')
    w = rotate(torch.as_tensor(weights,device='cuda'))
    error = torch.empty_like(w)
    result = np.empty((rows,cols//64,18),dtype='u1')
    for j in reversed(range(cols//64)):
        start,end = 64*j,64*j+64
        block = w[:,start:end]
        target = block
        if end < cols:
            target = torch.addmm(block,error[:,end:],lower[j,end:])
        result[:,j],decoded = project(dev,target,diag[j],table,exact=exact)
        error[:,start:end] = block-decoded
    if not torch.isfinite(error).all():
        raise ValueError('Invalid decoded weights')
    return result.reshape(rows,-1)
