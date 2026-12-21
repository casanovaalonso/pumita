"""P7 offline expert pipeline. Every candidate is evaluated after packing."""
from dataclasses import dataclass, field
import math
import torch

import amd_q2 as h64
import p1
import p2
import p3
import p4
import p6


@dataclass(frozen=True)
class Recipe:
    search: p1.Search = field(default_factory=p1.Search)
    # Zero selects scalar H64. Nonzero selects the trellis state width.
    w1_bits: int = 0
    w2_bits: int = 0
    seed: int = 7
    beam: int = 0
    fit_table: bool = False
    gaussian_steps: int = 0
    ldlq: bool = False
    rotations: int = 1
    latent_trials: int = 0
    permute: bool = False
    random_orders: int = 0
    swaps: int = 0
    kernel_budget: int = 0
    original_w2: bool = False
    cycles: int = 1
    sweeps: int = 0
    penalty: float = 0.1
    margin: float = 0.1
    reverse: bool = False

    def __post_init__(self):
        if not isinstance(self.search, p1.Search) or type(self.search.router) is not bool:
            raise ValueError('Invalid P1 configuration')
        for k in ('seed','beam','rotations','latent_trials','random_orders','swaps','kernel_budget',
                  'cycles','sweeps','w1_bits','w2_bits','gaussian_steps'):
            if type(getattr(self,k)) is not int or getattr(self,k)<0:
                raise ValueError(k)
        if any(k not in (0,6,8,12) for k in (self.w1_bits,self.w2_bits)):
            raise ValueError('Invalid trellis width')
        if self.rotations not in (1,4,16) or self.cycles not in (1,2) or self.sweeps>2:
            raise ValueError('Invalid search budget')
        if not self.permute and (self.random_orders or self.swaps):
            raise ValueError('Permutation search disabled')
        if any(type(x) is not bool for x in (self.permute,self.reverse,self.fit_table,self.original_w2,self.ldlq)):
            raise ValueError('Expected boolean flags')
        if self.original_w2 and not self.kernel_budget:
            raise ValueError('W2 control requires P6')
        if self.cycles!=1 and not self.kernel_budget:
            raise ValueError('Cycles require P6')
        if self.reverse and not self.sweeps:
            raise ValueError('Reverse order requires P5')
        if any(type(x) not in (float,int) or not math.isfinite(x) or x<0 for x in (self.penalty,self.margin)):
            raise ValueError('Invalid P5 penalty or margin')
        if (self.beam or self.fit_table or self.gaussian_steps or self.ldlq) and not (self.w1_bits or self.w2_bits):
            raise ValueError('Beam, table fitting and LDLQ require trellis')
        if self.w1_bits and self.w2_bits and self.search != p1.Search(router=self.search.router):
            raise ValueError('Scalar search options require a scalar matrix')
        if self.seed >= 2**32-16:
            raise ValueError('Seed outside uint32 range')

    @classmethod
    def parse(cls, row):
        return cls(**{**row, 'search':p1.Search(**row.get('search',{}))})

    @property
    def seeds(self):
        return [0]+list(range(self.seed+1,self.seed+self.rotations))


def scales(blob, shape, device):
    rows, cols = shape
    return torch.frombuffer(bytearray(blob[rows*cols//4:]),dtype=torch.float16).float().reshape(rows,-1,1).to(device)


def unpack(blob, shape, table, device):
    if len(blob) != math.prod(shape)*18//64:
        raise ValueError('Invalid record length')
    if table is not None:
        return p2.decode(blob,*shape,table)
    return h64.decode(blob,*shape).to(device)


def scalar(q,s):
    blob=h64.pack(q.contiguous(),s)
    torch.testing.assert_close(h64.decode(blob,*q.shape),q.cpu(),rtol=0,atol=0)
    return blob


def encode(w, x, g, seed, table, recipe):
    target=p3.rotate(w,seed)
    inputs=p3.rotate(x,seed)
    if table is None:
        return scalar(*p1.optimize(target,inputs,g,recipe.search))
    if recipe.search.router:
        inputs=inputs*g[:,None]
    blob=p2.encode(target,inputs,table,recipe.beam,ldlq=recipe.ldlq)
    if recipe.beam and len(inputs):
        alt=p2.encode(target,inputs[:0],table,recipe.beam)
        blob=p2.rerank(target,inputs,table,[blob,alt])
    return blob


def forward(x, q1, q2, seeds):
    h=h64.activation(p3.rotate(x,seeds[0])@q1.T)
    return p3.rotate(h,seeds[1])@q2.T


def loss(output,target):
    cost=(output-target).double().square().sum().item()
    if not math.isfinite(cost):
        raise ValueError('Nonfinite calibration loss')
    return cost


def decode_pair(blobs, shapes, tables, device):
    return tuple(unpack(b,s,t,device) for b,s,t in zip(blobs,shapes,tables,strict=True))


def select_input(weights,cal,recipe,tables,mixture=None):
    """Select one W1 seed shared by the layer, using the busiest eight experts."""
    if recipe.rotations==1:
        return 0
    z,ids,g=cal
    order=torch.bincount(ids.long().flatten()).argsort(descending=True,stable=True)[:8]
    def objective(seed):
        cost=0.
        if mixture is not None:
            trial=mixture.initial.clone()
        for i in order.tolist():
            a,b=torch.where(ids==i)
            w1,w2=weights(i)
            x=z[a].to(w1.device)
            target=h64.activation(x@w1.T)@w2.T
            blob=encode(w1,x,g[a,b].to(x.device),seed,tables[0],recipe)
            q=unpack(blob,w1.shape,tables[0],x.device)
            hidden=h64.activation(p3.rotate(x,seed)@q.T)
            if mixture is None:
                cost+=loss(hidden@w2.T,target)
            elif len(x):
                gates=g[a,b].to(x.device)
                second=encode(w2,h64.activation(x@w1.T),gates,0,tables[1],recipe)
                decoded=unpack(second,w2.shape,tables[1],x.device)
                trial[a]+=gates[:,None]*(p3.rotate(hidden,0)@decoded.T)-mixture.contributions[a,b]
        if mixture is not None:
            from p7_objective import projected_error
            return projected_error(mixture.reference,trial-mixture.reference,mixture.projection)
        return cost
    return p3.choose(recipe.seeds,objective)


def _trellis_rows(old, alt, mask, shape):
    # A row boundary always resets the trellis. Move its scales with its symbols.
    rows,cols=shape
    parts=[]
    for offset,width in ((0,cols//4),(rows*cols//4,cols//32)):
        def part(blob):
            return torch.frombuffer(bytearray(blob[offset:offset+rows*width]),dtype=torch.uint8).view(rows,width)
        parts.append(torch.where(mask.cpu()[:,None],part(alt),part(old)).numpy().tobytes())
    return b''.join(parts)


def _permute_record(blob, order, shape):
    rows, cols = shape
    parts = []
    for offset, width in ((0,cols//4),(rows*cols//4,cols//32)):
        data = torch.frombuffer(bytearray(blob[offset:offset+rows*width]),dtype=torch.uint8)
        parts.append(data.reshape(rows,width)[order.cpu()].numpy().tobytes())
    return b''.join(parts)


def expert(w1,w2,x,g,recipe,tables,first,objective=None):
    h=h64.activation(x@w1.T)
    target=h@w2.T
    score_output=objective.score if objective is not None else lambda y:loss(y,target)
    xr=p3.rotate(x,first)
    b1=encode(w1,x,g,first,tables[0],recipe)
    q1=unpack(b1,w1.shape,tables[0],x.device)
    hidden=h64.activation(xr@q1.T)

    def evaluate(matrix, inputs, decoded_hidden, seed):
        blob=encode(matrix,inputs,g,seed,tables[1],recipe)
        decoded=unpack(blob,matrix.shape,tables[1],x.device)
        score=score_output(p3.rotate(decoded_hidden,seed)@decoded.T)
        return score,blob,decoded

    identity=torch.arange(w1.size(0),device=w1.device)
    identity_key=tuple(identity.tolist())
    identity_zero=evaluate(w2,h,hidden,0)
    audit={}
    # Give the fixed router and trellis encoders a second legal candidate.
    # Keep both codecs and the shared W1 seed fixed. Never select on DEV.
    if objective is not None and len(x) and (recipe.search.router or any(t is not None for t in tables)):
        from dataclasses import replace
        plain=replace(recipe,search=replace(recipe.search,router=False))
        def alternative(w,v,seed,table):
            if table is not None:
                return encode(w,v[:0],g[:0],seed,table,plain)
            return encode(w,v,g,seed,table,plain)
        alt1=alternative(w1,x,first,tables[0])
        alt2=alternative(w2,h,0,tables[1])
        aq1,aq2=decode_pair((alt1,alt2),(w1.shape,w2.shape),tables,x.device)
        ah=h64.activation(xr@aq1.T)
        alt_score=score_output(p3.rotate(ah,0)@aq2.T)
        audit['alternative_selected']=alt_score<identity_zero[0]
        if audit['alternative_selected']:
            b1,q1,hidden=alt1,aq1,ah
            identity_zero=alt_score,alt2,aq2
    order=identity
    order_zero=identity_zero
    if recipe.permute and len(x):
        scores={identity_key:identity_zero[0]}
        best_key=(identity_zero[0],identity_key)

        def score_order(candidate):
            nonlocal order_zero,best_key
            key=tuple(candidate.tolist())
            if key not in scores:
                result=evaluate(w2.index_select(1,candidate),h.index_select(1,candidate),
                                hidden.index_select(1,candidate),0)
                scores[key]=result[0]
                if (result[0],key)<best_key:
                    best_key=(result[0],key)
                    order_zero=result
            return scores[key]

        order=p4.choose(w1,w2,x,score_order,recipe.random_orders,recipe.swaps,recipe.seed)

    def search(matrix, inputs, decoded_hidden, zero):
        seed=0
        best=zero
        if len(x):
            for candidate in recipe.seeds[1:]:
                result=evaluate(matrix,inputs,decoded_hidden,candidate)
                if result[0]<best[0]:
                    seed,best=candidate,result
        return seed,best

    second,result=search(w2,h,hidden,identity_zero)
    if not torch.equal(order,identity):
        permuted_w2=w2.index_select(1,order)
        permuted_hidden=hidden.index_select(1,order)
        alternate_seed,alternate=search(
            permuted_w2,h.index_select(1,order),permuted_hidden,order_zero)
        if alternate[0]<result[0]:
            second,result=alternate_seed,alternate
            # Move the independent W1 code rows and scales with W2 columns.
            b1=_permute_record(b1,order,w1.shape)
            q1=q1.index_select(0,order)
            w1,w2=p4.apply(w1,w2,order)
            hidden=permuted_hidden
        else:
            order=identity
    if recipe.permute and len(x):
        audit['order']=order.tolist()

    seeds=(first,second)
    best,b2,q2=result
    blobs=(b1,b2)
    audit.update(seeds=list(seeds),initial=best,cycles=[])
    if recipe.kernel_budget and len(x):
        if tables[0] is not None:
            other=encode(w1,x[:0],g[:0],first,tables[0],recipe)
            alt=unpack(other,w1.shape,tables[0],x.device)
            alternate_hidden=h64.activation(xr@alt.T)
        for _ in range(recipe.cycles):
            effective=w2 if recipe.original_w2 else p3.inverse(q2,second)
            if tables[0] is None:
                s=scales(blobs[0],q1.shape,x.device)
                candidate,stats=p6.refine(w1,w2,x,xr,q1,s,effective,budget=recipe.kernel_budget,
                                          objective=objective)
                b1=scalar(candidate,s)
            else:
                # Compare complete legal paths. Rank hidden-row substitutions
                # by exact change through the effective decoded W2.
                delta=alternate_hidden-hidden
                output=hidden@effective.T
                residual=output-target if objective is None else objective.local_residual(output)
                gain=-2*((residual@effective)*delta).sum(0)-effective.square().sum(0)*delta.square().sum(0)
                mask=torch.zeros_like(gain,dtype=torch.bool)
                idx=gain.argsort(descending=True,stable=True)[:recipe.kernel_budget]
                mask[idx]=gain[idx]>0
                b1=_trellis_rows(blobs[0],other,mask,w1.shape)
                stats=dict(path_rows=int(mask.sum()))
            new=unpack(b1,w1.shape,tables[0],x.device)
            proposed_hidden=h64.activation(xr@new.T)
            fixed_loss=score_output(p3.rotate(proposed_hidden,second)@q2.T)
            refit_loss,b2,refit_q2=evaluate(w2,proposed_hidden,proposed_hidden,second)
            retained='previous'
            if fixed_loss<best:
                best,blobs=fixed_loss,(b1,blobs[1])
                retained='w1_only'
            if refit_loss<best:
                best,blobs,q2=refit_loss,(b1,b2),refit_q2
                retained='w1_w2'
            if retained!='previous':
                q1,hidden=new,proposed_hidden
            audit['cycles'].append(dict(
                stats,attempted={'w1_only':fixed_loss,'w1_w2':refit_loss},
                retained=retained,retained_loss=best))
    audit['final']=best
    return blobs,audit
