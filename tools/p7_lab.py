"""Layer-7 laboratory for composable P1-P6 recipes. Never installs a production overlay."""
import argparse
from dataclasses import asdict
import hashlib
import shutil
from pathlib import Path
import tempfile
import time

import torch
from amd_q2 import ROOT, MODEL, activation, safe_open
from capture28 import GPU, sha
from eval28 import digest, save
from lab7 import control, read, reference
from lab7_bank import originals, SHAPES
from lab7_score import metrics
import p2
import p3
import p5
import p7_journal as journal
from p7 import Recipe, decode_pair, expert, forward, scalar, scales, select_input, unpack, encode, loss
from p7_objective import Mixture, project, projected_error, pullback


def make_tables(recipe,device):
    return {k:p2.table(k,recipe.seed,device,recipe.gaussian_steps)
            for k in sorted({recipe.w1_bits,recipe.w2_bits}-{0})}


def prepare(weights,cal,recipe,tables,device,mixture=None):
    """Freeze a common table and latent basis before individual expert searches."""
    if not recipe.fit_table and not recipe.latent_trials:
        return []
    z,ids,g=cal
    i=int(torch.bincount(ids.long().flatten()).argmax())
    a,b=torch.where(ids==i)
    w1,w2=weights(i)
    x=z[a].to(device)
    gates=g[a,b].to(device)
    h=activation(x@w1.T)
    if recipe.fit_table:
        # A table shared between W1 and W2 is fitted once using W1.
        for k,t in tables.items():
            w,v=(w1,x) if k==recipe.w1_bits else (w2,h)
            w,v=p3.rotate(w),p3.rotate(v)
            if recipe.search.router:
                v=v*gates[:,None]
            blob=p2.encode(w,v,t,recipe.beam,ldlq=recipe.ldlq)
            tables[k]=p2.fit_table(w,v,t,blob)
    if not recipe.latent_trials:
        return []
    target=h@w2.T
    objective=mixture.rows(a,b,gates) if mixture is not None else None
    def score(pairs):
        basis=p3.givens(x.size(1),pairs,dtype=x.dtype,device=device)
        mapped=x@basis.T
        blob=encode(w1@basis.T,mapped,gates,0,tables.get(recipe.w1_bits),recipe)
        q=unpack(blob,w1.shape,tables.get(recipe.w1_bits),device)
        output=activation(p3.rotate(mapped)@q.T)@w2.T
        return objective.score(output) if objective is not None else loss(output,target)
    rng=torch.Generator().manual_seed(recipe.seed)
    accepted=[]
    best=score(accepted)
    for _ in range(recipe.latent_trials):
        i,j=torch.randperm(x.size(1),generator=rng)[:2].tolist()
        angle=float(torch.rand((),generator=rng)-.5)
        candidate=accepted+[[i,j,angle]]
        value=score(candidate)
        if value<best:
            best,accepted=value,candidate
    return accepted


def change_basis(z,pairs):
    if not pairs:
        return z
    return z@p3.givens(z.size(1),pairs,dtype=z.dtype,device=z.device).T


def projection():
    index=read(MODEL/'consolidated.safetensors.index.json')['weight_map']
    hashes=read(ROOT/'results/domain/model_sha256.json')
    def matrix(name):
        key='layers.7.routed_expert_'+name+'.weight'
        file=MODEL/index[key]
        if sha(file)!=hashes[file.name]:
            raise ValueError('Projection shard mismatch')
        with safe_open(file,framework='pt',device='cpu') as src:
            return src.get_tensor(key).float()
    return matrix('norm'),matrix('up_proj')


def calibration_mixture(cal,weights,control_path,proj,device,shapes=SHAPES,count=512):
    """Build the original mixture and per-route H64 contributions once."""
    z,ids,g=cal
    ref=torch.zeros_like(z,device=device)
    parts=torch.zeros((*ids.shape,z.size(1)),device=device,dtype=z.dtype)
    with control_path.open('rb') as f:
        for i in range(count):
            blobs=[f.read(m*n*18//64) for m,n in shapes]
            a,b=torch.where(ids==i)
            if not len(a):
                continue
            x=z[a].to(device)
            gates=g[a,b,None].to(device)
            w1,w2=weights(i)
            ref[a]+=gates*(activation(x@w1.T)@w2.T)
            pair=decode_pair(blobs,shapes,(None,None),device)
            parts[a,b]=gates*forward(x,*pair,(0,0))
        if f.read(1):
            raise ValueError('Unexpected trailing H64 data')
    return Mixture(ref,parts,tuple(t.to(device) for t in proj))


def joint(cal, entries, audits, shapes, tables, recipe, device, errors, ref, proj, scratch, projected=False):
    z,ids,g=cal
    if projected:
        ref=ref.to(device)
        proj=tuple(t.to(device) for t in proj)
    def row_loss(tokens,delta):
        return projected_error(ref[tokens],delta.to(device),proj)
    steps={}
    def propose(i,residual,error,current):
        a,b=torch.where(ids==i)
        gates=g[a,b,None].to(device)
        x=z[a].to(device)
        pair=entries[i]
        if current is not None:
            pair=(pair[0],journal.load(*current)[1])
        q1,q2=decode_pair(pair,shapes,tables,device)
        first,second=audits[i]['seeds']
        h=p3.rotate(activation(p3.rotate(x,first)@q1.T),second)
        base=h@q2.T
        def generate():
            weighted=h*gates
            signal=residual.to(device)
            scale=1.
            if projected:
                # Normalize the penalty to the units of the projected loss.
                signal,scale=pullback(ref[a]+signal,ref[a],proj)
            grad=(signal+recipe.penalty*scale*gates*error.to(device)).T@weighted
            curvature=(1+recipe.penalty)*(weighted.square()*scale).sum(0)
            if tables[1] is None:
                # One legal adjacent symbol per output row. W1 and scales remain fixed.
                s=scales(pair[1],q2.shape,device)
                width=(2*s).expand(-1,-1,64).reshape_as(q2)
                direction=-grad.sign()
                gain=width*(2*grad.abs()-width*curvature)
                gain.masked_fill_(q2*direction>=1.5*width,0)
                val,col=gain.max(1)
                row=torch.arange(len(q2),device=device)
                candidate=q2.clone()
                candidate[row,col]+=(val>0)*width[row,col]*direction[row,col]
                blob=scalar(candidate,s)
            else:
                # Regenerate complete paths instead of editing dependent symbols.
                target=q2-grad/curvature.sum().clamp_min(1e-12)
                blob=p2.encode(target,weighted,tables[1],recipe.beam,ldlq=recipe.ldlq)
            return blob
        steps[i]=steps.get(i,0)+1
        handle,blob=entries.proposal(i,steps[i],
            (*pair,residual.contiguous().numpy(),error.contiguous().numpy()),generate)
        restored=unpack(blob,q2.shape,tables[1],device)
        yield handle,error+(h@restored.T-base).cpu()

    choices,report=p5.compensate(ids,g,errors,propose,penalty=recipe.penalty,margin=recipe.margin,
        sweeps=recipe.sweeps,reverse=recipe.reverse,scratch=scratch,
        row_loss=row_loss if projected else None,
        block_loss=lambda r:projected_error(ref,r.to(ref.device),proj))
    for i,handle in choices.items():
        if handle is not None and journal.load(*handle)[1]==entries[i][1]:
            choices[i]=None
    report['changed_experts']=[i for i,v in choices.items() if v is not None]
    return choices,report


def _fingerprint(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy()).hexdigest()


@torch.inference_mode()
def build(folder,cal,weights,recipe,device,identity,*,shapes=SHAPES,count=512,proj=None,checkpoint=None,mixture=None):
    """Keep immutable per-expert checkpoints separate from the published bank."""
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        scratch=Path(tmp)
        return _build(folder,cal,weights,recipe,device,identity,shapes,count,proj,
                      checkpoint or scratch/'records',scratch,mixture)


def _build(folder,cal,weights,recipe,device,identity,shapes,count,proj,checkpoint,scratch,mixture):
    start=time.perf_counter()
    native=weights
    native_z=cal[0]
    z,ids,g=cal
    if not len(z) or ids.min()<0 or ids.max()>=count:
        raise ValueError('Invalid expert coverage')
    widths=[a*b*18//64 for a,b in shapes]
    binding=dict(identity=identity,recipe=asdict(recipe),shapes=shapes,count=count,
                 calibration=[_fingerprint(t) for t in cal])
    if mixture is not None:
        mixture.reset()
        proj=mixture.projection
        binding['projected']=[_fingerprint(t) for t in (*proj,mixture.reference,mixture.initial)]
    entries=journal.Journal(checkpoint,binding,widths)
    # Freeze learned tables and the common seed once; never mix preparation
    # runs if an accelerator reduction differs by a few ulps.
    prepared=checkpoint/'prepare.rec'
    tables=make_tables(recipe,device)
    if prepared.exists():
        setup,raw=journal.load(prepared,entries.key)
        pairs=setup['basis']
        first=setup['first']
        for k,t in tables.items():
            n=t.numel()*4
            tables[k]=torch.frombuffer(bytearray(raw[:n]),dtype=torch.float32).to(device)
            raw=raw[n:]
        if raw:
            raise ValueError('Unexpected table data')
        entries.previous_seconds+=setup['seconds']
    else:
        pairs=prepare(weights,cal,recipe,tables,device,mixture)
    if pairs:
        def transformed(i):
            w1,w2=native(i)
            return change_basis(w1,pairs),w2
        weights=transformed
        z=change_basis(z,pairs)
        cal=(z,ids,g)
    codecs=(tables.get(recipe.w1_bits),tables.get(recipe.w2_bits))
    table_bytes=b''.join(t.cpu().numpy().astype('<f4').tobytes() for t in tables.values())
    if not prepared.exists():
        first=select_input(weights,cal,recipe,codecs,mixture)
        journal.store(prepared,entries.key,dict(basis=pairs,first=first,seconds=time.perf_counter()-start),table_bytes)
    audits,errors=[],{}
    ref=torch.zeros_like(z) if recipe.sweeps else None
    for i in range(count):
        a,b=torch.where(ids==i)
        x=z[a].to(device)
        gates=g[a,b].to(device)
        objective=mixture.rows(a,b,gates) if mixture is not None and len(a) else None
        def create():
            return expert(*weights(i),x,gates,recipe,codecs,first,objective)
        blobs,audit=entries.ensure(i,create)
        audits.append(audit)
        if (objective is not None or recipe.sweeps) and len(a):
            pair=decode_pair(blobs,shapes,codecs,device)
            decoded=forward(x,*pair,audit['seeds'])
            if objective is not None:
                mixture.current[a]=objective.mixture(decoded)
        if recipe.sweeps and len(a):
            w1,w2=native(i)
            original=activation(native_z[a].to(device)@w1.T)@w2.T
            ref[a]+=original.cpu()*g[a,b,None]
            err=(decoded-original).cpu()
            errors[i]=p5.ErrorFile.store(scratch/f'b{i}.raw',err)
        if count>=64 and (i+1)%32==0:
            print(f'Experts {i+1}/{count}, reused {entries.reused}',flush=True)
    choices,adjustment={},None
    if recipe.sweeps:
        choices,adjustment=joint(cal,entries,audits,shapes,codecs,recipe,device,errors,ref,
                                 proj if proj is not None else projection(),scratch,mixture is not None)
    path=folder/'experts.bin'
    with path.open('xb') as f:
        for i in range(count):
            w1,w2=entries[i]
            if choices.get(i) is not None:
                w2=journal.load(*choices[i])[1]
            f.write(w1)
            f.write(w2)
    tablefile=folder/'tables.bin'
    tablefile.write_bytes(table_bytes)
    # Read back the published grid, never report an attempted P6 update as
    # the final expert. Measure the unweighted SSE against native MXFP4.
    if mixture is not None:
        stored=torch.zeros_like(mixture.reference)
    with path.open('rb') as f:
        for i,audit in enumerate(audits):
            audit['post_p6']=audit.pop('final')
            audit['p5_changed']=choices.get(i) is not None
            a,b=torch.where(ids==i)
            blobs=[f.read(n) for n in widths]
            if not len(a):
                audit['final']=0.
                continue
            w1,w2=native(i)
            original=activation(native_z[a].to(device)@w1.T)@w2.T
            q=decode_pair(blobs,shapes,codecs,device)
            final=forward(z[a].to(device),*q,audit['seeds'])
            audit['final']=loss(final,original)
            if mixture is not None:
                stored[a]+=final*g[a,b,None].to(device)
    report=dict(experts=audits,compensation=adjustment)
    if mixture is not None:
        def score(y):
            return projected_error(mixture.reference,y-mixture.reference,proj)
        report['projected_sse']=dict(control=score(mixture.initial),before_p5=score(mixture.current),
                                     final=score(stored))
        expected=adjustment['block_after'] if adjustment else report['projected_sse']['before_p5']
        if abs(report['projected_sse']['final']-expected)>1e-5*max(1.,expected):
            raise ValueError('Stored projected loss differs from selected mixture')
    save(folder/'audit.json',report)
    manifest=dict(format='lab7-p7-v2',identity=identity,recipe=asdict(recipe),
                  shapes=[list(s) for s in shapes],count=count,
                  seeds=[a['seeds'] for a in audits],basis=pairs,bank=sha(path),tables=sha(tablefile),
                  audit=sha(folder/'audit.json'),seconds=time.perf_counter()-start,
                  reused_experts=entries.reused,prior_compute_seconds=entries.previous_seconds)
    save(folder/'manifest.json',manifest)
    save(folder/'checksum.json',dict(manifest=sha(folder/'manifest.json')))
    return manifest


@torch.inference_mode()
def replay(folder,dev,device,expected):
    meta=read(folder/'manifest.json')
    if (meta!=expected or meta['format']!='lab7-p7-v2'
            or read(folder/'checksum.json')!=dict(manifest=sha(folder/'manifest.json'))):
        raise ValueError('Experimental manifest mismatch')
    r=Recipe.parse(meta['recipe'])
    path=folder/'experts.bin'
    tablefile=folder/'tables.bin'
    if (sha(path)!=meta['bank'] or sha(tablefile)!=meta['tables']
            or sha(folder/'audit.json')!=meta['audit']):
        raise ValueError('Changed artifact')
    shapes=meta['shapes']
    widths=[a*b*18//64 for a,b in shapes]
    z,ids,g=dev
    z=change_basis(z,meta['basis'])
    if (path.stat().st_size!=sum(widths)*meta['count'] or ids.min()<0 or ids.max()>=meta['count']
            or len(meta['seeds'])!=meta['count'] or len({s[0] for s in meta['seeds']})!=1
            or any(seed not in r.seeds for seeds in meta['seeds'] for seed in seeds)):
        raise ValueError('Invalid experimental layout')
    tables={}
    with tablefile.open('rb') as f:
        for k in sorted({r.w1_bits,r.w2_bits}-{0}):
            tables[k]=torch.frombuffer(bytearray(f.read(4<<k)),dtype=torch.float32).to(device)
            if len(tables[k])!=1<<k or not torch.isfinite(tables[k]).all():
                raise ValueError('Invalid trellis table')
        if f.read(1):
            raise ValueError('Unexpected trailing table bytes')
    codecs=(tables.get(r.w1_bits),tables.get(r.w2_bits))
    output=torch.zeros_like(z)
    with path.open('rb') as f:
        for i,seeds in enumerate(meta['seeds']):
            a,b=torch.where(ids==i)
            pair=decode_pair([f.read(n) for n in widths],shapes,codecs,device)
            if len(a):
                output[a]+=forward(z[a].to(device),*pair,seeds).cpu()*g[a,b,None]
    return output


@torch.inference_mode()
def run(factor,recipes,objective='projected'):
    from lab7_data import load
    if torch.cuda.get_device_name(0)!=GPU:
        raise ValueError('Wrong GPU')
    cache=ROOT/'build/lab7'
    cache.mkdir(parents=True,exist_ok=True)
    frozen=control(ROOT/'build/scale'/f'x{factor}',factor)
    cal,dev,docs,traces=load(ROOT,factor,cache)
    scripts=[*ROOT.glob('tools/p[1-7]*.py'),*ROOT.glob('tools/lab7*.py'),
             ROOT/'tools/amd_q2.py',ROOT/'tools/eval28.py']
    if objective not in ('projected','legacy'):
        raise ValueError('Unknown objective')
    proj=projection()
    identity=dict(layer=7,factor=factor,control=frozen,traces=traces,torch=str(torch.__version__),
                  objective=objective,projection=[_fingerprint(t) for t in proj],
                  device=GPU,scripts={p.name:sha(p) for p in scripts})
    root=cache/'p7'/digest(identity)
    root.mkdir(exist_ok=True,parents=True)
    with journal.exclusive(root):
        save(root/'inputs.json',identity)
        execute(root,recipes,frozen,cal,dev,docs,proj,objective)


def execute(root,recipes,frozen,cal,dev,docs,proj,objective):
    rows=[]
    mixture=None
    with originals(ROOT,'cuda') as weights:
        ref=reference(root,dev,weights,'cuda')
        projected_ref=project(ref,proj)
        for recipe in dict.fromkeys([Recipe(),*recipes]):
            key=digest(asdict(recipe))
            dest=root/key
            print('Checking',key,asdict(recipe),flush=True)
            if not dest.exists():
                if objective=='projected' and rows and mixture is None:
                    mixture=calibration_mixture(cal,weights,root/rows[0]['key']/'experts.bin',proj,'cuda')
                # Final bank + staged records, P5 proposals, disk-backed error
                # snapshots and 256 MiB headroom for metadata and filesystem.
                bank_bytes=sum(a*b*18//64 for a,b in SHAPES)*512
                error_bytes=cal[1].numel()*cal[0].size(1)*4
                needed=2*bank_bytes+(256<<20)
                if recipe.sweeps:
                    needed+=recipe.sweeps*bank_bytes//2+(recipe.sweeps+1)*error_bytes
                pending=root/'pending'/key[:24]
                staged=sum(p.stat().st_size for p in pending.glob('*.rec'))
                if shutil.disk_usage(root).free+staged<needed:
                    raise RuntimeError(f'Insufficient disk space for recipe {key}')
                with tempfile.TemporaryDirectory(dir=root) as tmp:
                    work=Path(tmp)/'bank'
                    work.mkdir()
                    meta=build(work,cal,weights,recipe,'cuda',root.name,checkpoint=pending,
                               proj=proj,mixture=mixture)
                    if recipe==Recipe() and meta['bank']!=frozen:
                        raise ValueError('Control does not reproduce H64')
                    work.rename(dest)
                    entries_to_clean=pending.resolve()
                    if entries_to_clean.parent!=(root/'pending').resolve() or entries_to_clean.name!=key[:24]:
                        raise ValueError('Unexpected checkpoint path')
                    # Only remove the journal records this recipe created.
                    for record in pending.iterdir():
                        if (record.name in ('prepare.rec','binding.json') or
                                (record.suffix=='.rec' and record.stem[0] in 'ep'
                                 and record.stem[1:].replace('-','').isdigit())):
                            record.unlink()
            meta=read(dest/'manifest.json')
            if (meta['identity']!=root.name or Recipe.parse(meta['recipe'])!=recipe
                    or meta['count']!=512 or meta['shapes']!=[list(s) for s in SHAPES]
                    or (recipe==Recipe() and meta['bank']!=frozen)):
                raise ValueError('Cache does not match recipe or frozen control')
            start=time.perf_counter()
            out=replay(dest,dev,'cuda',meta)
            projected=metrics(projected_ref,project(out,proj),docs)
            row=dict(key=key,recipe=asdict(recipe),manifest=sha(dest/'manifest.json'),
                     build_seconds=meta['seconds'],prior_compute_seconds=meta['prior_compute_seconds'],
                     reused_experts=meta['reused_experts'],eval_seconds=time.perf_counter()-start,
                     bytes={p.name:p.stat().st_size for p in dest.iterdir()},
                     metrics=metrics(ref,out,docs),projected=projected)
            rows.append(row)
            publish(root,rows)
            print('Projected L2',projected['relative_l2'],'gain %',row['projected_improvement_pct'],
                  'mixture L2',row['metrics']['relative_l2'],flush=True)
    report=root/('ranking-'+digest([r['key'] for r in rows])[:16]+'.json')
    print(report)


def publish(root,rows):
    row=rows[-1]
    row['improvement_pct']=100*(1-row['metrics']['relative_l2']/rows[0]['metrics']['relative_l2'])
    ranking='improvement_pct'
    if 'projected' in row:
        ranking='projected_improvement_pct'
        row[ranking]=100*(1-row['projected']['relative_l2']/rows[0]['projected']['relative_l2'])
    save(root/('metrics-'+row['key']+'.json'),row)
    report=root/('ranking-'+digest([r['key'] for r in rows])[:16]+'.json')
    save(report,sorted(rows,key=lambda r:-r[ranking]))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--factor',type=int,choices=(4,16),default=4)
    parser.add_argument('--matrix',required=True,type=Path)
    parser.add_argument('--objective',choices=('projected','legacy'),default='projected')
    args=parser.parse_args()
    rows=read(args.matrix)
    if not isinstance(rows,list) or not rows:
        parser.error('Expected a nonempty array of P7 recipes')
    run(args.factor,[Recipe.parse(r) for r in rows],args.objective)
