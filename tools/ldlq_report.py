"""Paired confidence intervals and an incremental self-contained local report."""
from collections import Counter
import math
import numpy as np
from eval28 import evaluation_metrics, paired, aggregate, save
from ldlq_runtime import RUN, read


def interval(rows):
    a = np.array(rows,dtype='f8')
    rng = np.random.default_rng(42)
    reps = np.concatenate([a[rng.integers(len(a),size=(100,len(a)))].sum(1) for _ in range(100)])
    return np.percentile(reps[:,0]/reps[:,1],[2.5,97.5]).tolist()


def compare(ref,candidate):
    out = paired(ref,candidate)
    sources = {}
    for a,b in zip(ref,candidate,strict=True):
        sums = sources.setdefault(a['source'],np.zeros(2))
        sums += [sum(y['kl']-x['kl'] for x,y in zip(a['rows'],b['rows'],strict=True)),len(a['rows'])]
    data = list(sources.values())
    diff,count = np.sum(data,axis=0)
    return dict(out,delta_kl=float(diff/count),kl_ci95=interval(data))


def quality(records):
    metrics = {}
    for mode,group in records.items():
        stats = evaluation_metrics(group)
        buckets = {}
        for a,b in [(0,128),(128,512),(512,2048)]:
            rows = [r for d in group for r in d['rows'][a:b]]
            if rows:
                buckets[f'{a+1}-{b}'] = aggregate(rows)
        metrics[mode] = dict(stats,position=buckets)
    comparisons = {}
    for mode,group in records.items():
        if mode=='ldlq':
            continue
        def select(name,domain):
            return [d for d in records[name] if domain=='all' or d['domain']==domain]
        comparisons[mode] = {k:compare(select(mode,k),select('ldlq',k)) for k in metrics[mode]['metrics']}
    return dict(models=metrics,ldlq_minus=comparisons)


def functional(records):
    out = {}
    for name in ('HumanEval','GSM8K'):
        task = {k:[r for r in v if r['id'].startswith(name)] for k,v in records.items()}
        scores,changes = {},{}
        for mode,rows in task.items():
            counts = dict(Counter(r['result'] for r in rows))
            pct = counts.get('pass',0)/len(rows) if 'pending' not in counts else None
            scores[mode] = dict(n=len(rows),accuracy=pct,counts=counts,truncated=sum(r['truncated'] for r in rows))
            if mode=='ldlq':
                continue
            delta = {}
            for a,b in zip(rows,task['ldlq'],strict=True):
                if a['id']!=b['id']:
                    raise ValueError('Unpaired tasks')
                delta[a['id']] = int(b['result']=='pass')-int(a['result']=='pass')
            if not any(r['result']=='pending' for r in rows+task['ldlq']):
                changes[mode] = dict(delta=sum(delta.values())/len(rows),by_id=delta,
                                     ci95=interval([[v,1] for v in delta.values()]))
        out[name] = dict(scores=scores,ldlq_minus=changes)
    return out


def render():
    lines = ['# Validation of Trellis 4,096 + LDLQ ×4','',
             'All four models use the Vulkan engine across 28 MoE layers with independent routing. '
             'KL uses Mistral MXFP4 as reference. Differences equal LDLQ minus control.',
             '']
    for stage in ('dev','confirmation'):
        path = RUN/(stage+'-quality.json')
        if not path.exists():
            continue
        results = read(path)
        lines.extend([f'## {stage}','','| Model | Domain | Tokens | PPL | KL | Top 1 | Top 5 | Routes | L1 |',
                      '|---|---|---:|---:|---:|---:|---:|---:|---:|'])
        for mode,stats in results['models'].items():
            for domain,v in stats['metrics'].items():
                lines.append(f"| {mode} | {domain} | {v['tokens']} | {v['ppl']:.4f} | {v['kl']:.5f} | "
                             f"{v['top1']:.2%} | {v['top5']:.2%} | {v['overlap']:.2%} | {v['l1']:.4f} |")
        lines.extend(['','The 95% intervals use 10,000 resamples per source.',''])
        for name,groups in results['ldlq_minus'].items():
            v = groups['all']
            lines.append(f"- Against {name}, PPL ratio {v['ppl_ratio']:.4f} "
                         f"({v['ratio_ci95'][0]:.4f} to {v['ratio_ci95'][1]:.4f}), "
                         f"ΔKL {v['delta_kl']:.5f} ({v['kl_ci95'][0]:.5f} to {v['kl_ci95'][1]:.5f}).")
        lines.append('')
    if (RUN/'bench.json').exists():
        lines.extend(['## Performance','','| Model | Input | Test | Steps | t/s | p95 ms |',
                      '|---|---:|---|---:|---:|---:|'])
        for v in read(RUN/'bench.json')['summary']:
            if v['steps']:
                lines.append(f"| {v['model']} | {v['prompt']} | {v['kind']} | {v['steps']} | "
                             f"{v['tps']:.3f} | {v['p95_ms']:.2f} |")
    if (RUN/'functional.json').exists():
        for task,res in read(RUN/'functional.json').items():
            lines.extend(['',f'## {task}',''])
            for mode,s in res['scores'].items():
                pct = 'pending' if s['accuracy'] is None else format(s['accuracy'],'.2%')
                lines.append(f"- {mode} on {s['n']} problems scored {pct}. Truncations {s['truncated']}.")
    lines.extend(['','Without predefined functional margins, we report tradeoffs in quality, size '
                  'and speed. This comparison excludes the blind release test.'])
    temp = RUN/'report.tmp'
    temp.write_text('\n'.join(lines)+'\n',encoding='utf8')
    temp.replace(RUN/'report.md')
