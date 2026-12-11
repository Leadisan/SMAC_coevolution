"""Verify historical branch semantics; normalize missing measurements only as unconfirmed endpoints."""
import argparse
import gzip
import json
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(HERE))
from train import SEEDS,STUDY,read,save,summarize
from features import extract
from feedback import describe

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--round',type=int,required=True);args=ap.parse_args()
    rnd=HERE/f'round_{args.round:03}';old=[];sources=[]
    getter=extract
    summarizer=summarize
    if (rnd/'runtime_module.txt').exists() and (rnd/'runtime_module.txt').read_text().strip()=='direction_contact_runtime':
        from contact_features import extract as getter
    if (rnd/'runtime_module.txt').exists() and (rnd/'runtime_module.txt').read_text().strip()=='direction_pair_runtime':
        from reachable_pair import extract as getter
        from summary import summarize_relative as summarizer
    for f in sorted((STUDY/'data/historical').glob('anchor-*.json.gz')):
        with gzip.open(f,'rt') as i:g=json.load(i)
        s=g['opportunities'][0]; scores={}
        for a in s['lower']:
            b=s['branches'][str(a)]
            actual=bool(b['known'] and b['accepted'] and b['displaced'] and b['actual'])
            joint=bool(actual and b['returned'])
            if b['known']:
                assert actual==b['actual'] and joint==b['joint']
            else:
                assert b['actual'] is not True and b['joint'] is not True
            scores[a]=[float(v) for v in (joint,joint and b['alive4'],actual,b['loss4'],not b['alive4'],b['known'])]
        old.append(dict(scene=g['seed'],step=s['step'],owner=s['owner'],target=s['target'],strong=s['strong'],
              features=getter(s['payload'],s['owner'],s['target'],s['lower'],s['inputs'],s['prev_public']),outcomes=scores))
        sources.append(str(f.relative_to(STUDY)))
    assert len(old)==11
    summaries={}
    for arm in ('control','revised'):
        for seed in SEEDS:
            path=rnd/arm/f'seed-{seed}'
            card=read(path/'validation_choices.json')
            paired,detail=summarizer(old,read(path/'policy.json'));save(path/'historical_choices.json',detail)
            summary=describe(card);summary['historical']=paired
            for name,idx in [('FIX3',10),('KEEP2',9)]:
                d=detail[idx];summary[name]=dict(scene=d['scene'],step=d['step'],strong=d['strong'],choice=d['choice'],scores=d['predicted'],observed=d['observed'])
            summaries[f'{arm}_{seed}']=summary
    save(rnd/'development_feedback.json',dict(scope='held-out entire fitting scenes and separate 11 historical decisions. Unobserved actual/joint remain unknown with explicit known flag and do not earn confirmed success.',sources=sources,results=summaries))
    print({k:(v['counts'],v['FIX3']['choice'],v['KEEP2']['choice']) for k,v in summaries.items()})
if __name__=='__main__':main()
