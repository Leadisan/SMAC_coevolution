"""Describe correctable mistakes and preserve successful choices only on developer forks."""
import argparse
from collections import Counter
from pathlib import Path

from train import HERE, STUDY, SEEDS, read, digest, load_cases, save, summarize
from direction_score import OUTCOMES

def describe(records):
    counts=Counter()
    examples={}
    for row in records:
        ref=row['strong']
        actual={int(k):v for k,v in row['observed'].items()}
        scored={int(k):v for k,v in row['predicted'].items()}
        chosen=row['choice']
        best=max(actual,key=lambda a:(actual[a][1],actual[a][0],actual[a][2],-actual[a][4],-actual[a][3]))
        label='fix' if actual[chosen][0]>actual[ref][0] else 'regression' if actual[chosen][0]<actual[ref][0] else 'kept_correct' if actual[chosen][0] else 'missed_fix' if actual[best][0] else 'no_joint_anywhere'
        counts[label]+=1
        if label not in examples:
            examples[label]=dict(scene=row['scene'],step=row['step'],strong=ref,chosen=chosen,
                actual={a:{k:round(v[i],3) for i,k in enumerate(OUTCOMES)} for a,v in actual.items()},
                predicted={a:{k:round(float(x),3) for k,x in z.items()} for a,z in scored.items()})
        if label=='missed_fix':
            counts['missed_fix_safety_blocked']+=not scored[best]['eligible']
            counts['missed_fix_scored_below_reference']+=scored[best]['score']<=scored[ref]['score']
        counts['all_unknown']+=all(not v[-1] for v in actual.values())
    return dict(counts=counts,examples=examples)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--round',type=int,required=True);args=ap.parse_args()
    r=HERE/f'round_{args.round:03}'
    files=sorted((STUDY/'data/historical').glob('anchor-*.json.gz'))
    assert len(files)==11
    old=load_cases({str(f.relative_to(STUDY)):digest(f) for f in files})
    summaries={}
    for arm in ('control','revised'):
        for seed in SEEDS:
            f=r/arm/f'seed-{seed}'
            card=read(f/'validation_choices.json')
            summary=describe(card)
            hist,detail=summarize(old,read(f/'policy.json'))
            save(f/'historical_choices.json',detail)
            summary['historical']=hist
            for name,idx in [('FIX3',10),('KEEP2',9)]:
                d=detail[idx]
                summary[name]=dict(scene=d['scene'],step=d['step'],strong=d['strong'],choice=d['choice'],
                                   scores=d['predicted'],observed=d['observed'])
            summaries[f'{arm}_{seed}']=summary
    save(r/'development_feedback.json',dict(scope='held-out entire fitting scenes and separate 11 named historical choices. No independent confirmation data.',results=summaries))
    print({k:v['counts'] for k,v in summaries.items()})
if __name__=='__main__':main()
