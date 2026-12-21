"""P1 search variants. All transformations happen offline, before H64 packing."""
from dataclasses import dataclass
import torch
if __package__:
    from .amd_q2 import quantize,coordinate_steps,activation,rotate
    from .p1_router import weight_inputs
    from .p1_scales import refine_scales
    from .p1_pairs import refine_pairs
else:
    from amd_q2 import quantize,coordinate_steps,activation,rotate
    from p1_router import weight_inputs
    from p1_scales import refine_scales
    from p1_pairs import refine_pairs


@dataclass(frozen=True)
class Search:
    steps: int=4
    scales: int=0
    pairs: int=0
    router: bool=False

    def __post_init__(self):
        if any(type(n)!=int or n<0 for n in (self.steps,self.scales,self.pairs)):
            raise ValueError('Nonnegative integer search budgets required')

    @property
    def label(self):
        return f's{self.steps}-a{self.scales}-p{self.pairs}-g{int(self.router)}'


@torch.inference_mode()
def optimize(w,x,weights,search,statistics=None):
    """X is already rotated. Alternate fixed-level rescaling and greedy sweeps."""
    if search.router:
        x=weight_inputs(x,weights)
    q,s=quantize(w,x,0)[0]
    if not len(x):
        return q,s
    accepted=[] if statistics is not None else None
    scale_edits=[]
    pair_edits=[]
    for sweep in range(search.scales+1):
        q=coordinate_steps(w,x,q,s,search.steps,accepted)
        if sweep<search.scales:
            prev=s
            q,s=refine_scales(w,x,q,s)
            if statistics is not None:
                scale_edits.append((s!=prev).sum())
    for _ in range(search.pairs):
        prev=q
        q=refine_pairs(w,x,q,s,topk=8)
        if statistics is not None:
            pair_edits.append((q!=prev).sum())
    if statistics is not None:
        for name,counts in [('single_changes',accepted),('scale_changes',scale_edits),
                            ('pair_stage_changes',pair_edits)]:
            statistics[name]=statistics.get(name,0)+int(sum(counts))
    return q,s


def expert(w1,w2,x,weights,search,statistics=None):
    # The hidden input uses the original unweighted activation, even for g².
    h=activation(x@w1.T)
    return (optimize(rotate(w1),rotate(x),weights,search,statistics),
            optimize(rotate(w2),rotate(h),weights,search,statistics))
