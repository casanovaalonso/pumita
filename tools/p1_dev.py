"""Validate a completed 28-layer P1 bank in the checkout containing the scale controls."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tests'))
from check_h64_28 import main as parity
from p1 import Search
from scale_eval import verified_dev,start,RUN,BASE
from long_run import read,summary,compare,folder
from eval28 import evaluate,validate,save,sha


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('factor',type=int,choices=(4,16,64))
    parser.add_argument('label')
    parser.add_argument('--baseline-steps',type=int,choices=(4,16),default=4)
    args=parser.parse_args()
    base=BASE/f'x{args.factor}'
    if Path(args.label).name!=args.label or not args.label.startswith('s'):
        parser.error('Expected a P1 label, e.g. s4-a1-p0-g0')
    dest=base/args.label
    meta=read(dest/'manifest.json')
    if (Search(**meta['p1']).label!=args.label or meta['capture']!=sha(base/'capture.json')
            or meta['positions']!=3456*args.factor):
        raise ValueError('Recipe mismatch')
    control=folder(args.factor,args.baseline_steps)
    if read(control/'manifest.json')['capture']!=meta['capture']:
        raise ValueError('Unpaired calibration traces')
    docs=verified_dev()
    validate(docs,read(base/'cal.json'))
    start(docs)
    reference=summary(control)
    parity(dest)
    evaluate('h64',docs,RUN,dest,True)
    result=summary(dest)
    change=compare(reference,result)
    name=f"p1-x{args.factor}-{args.label}-vs{args.baseline_steps}.json"
    save(RUN/name,dict(control=reference['manifest'],model=result['manifest'],change=change))
    print(change)


if __name__=='__main__':
    main()
