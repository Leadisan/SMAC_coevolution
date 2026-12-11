"""Prespecified human diagnostic: rerank only when a clear improvement can replace an overlapping strong move."""
import json
from collections import Counter
from pathlib import Path
import sys
import numpy as np

from short_steps import HERE, held, read, record
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'artifacts/route_return_v2_20261119/learning'))
from route_runtime import rule_choice


def evaluate(rows):
    n=len(rows); group=Counter();by={}
    for z in rows:
        base,alt=z['base'],z['alt'];group['opportunities']+=1;group['eligible_window']+=z['changed'];group['joint_gain']+=bool(alt['joint'] and not base['joint']);group['joint_loss']+=bool(base['joint'] and not alt['joint']);
        for name,field in [('joint','joint'),('actual','actual'),('alive4','alive4'),('death4','dead'),('loss4','loss4')]:
            for side,x in [('strong',base),('alternative',alt)]:
                val=1-int(x['alive4']) if field=='dead' else x[field]
                group[name+'_'+side]+=val
        by.setdefault(z['seed'],[]).append(z)
    # Differences are calculated over the same windows and same initial units.
    out={'counts':dict(group),'scenes':len(by),'changed_scenes':len({z['seed'] for z in rows if z['changed']}),'contrasts':{}}
    for name,field in [('joint','joint'),('actual','actual'),('death4','alive4'),('loss4','loss4')]:
        sign=-1 if name=='death4' else 1
        a=np.asarray([(len(rr),sum(sign*(float(z['alt'][field])-float(z['base'][field])) for z in rr)) for rr in by.values()]); draw=np.random.default_rng(11226).integers(0,len(a),(12000,len(a))); agg=a[draw].sum(1)
        out['contrasts'][name]=dict(delta=a[:,1].sum()/a[:,0].sum(),ci95=np.quantile(agg[:,1]/agg[:,0],[.025,.975]).tolist())
    return out


def run():
    dist=read(HERE/'step_distance.json.gz')['samples'];items=[]; examples={}
    for p in sorted((HERE/'shards').glob('*.gz')):
        for w in read(p)['opportunities']:
            scores={int(a):record(w,a,0.)['ally_gap'] for a in w['branches']};strong=w['strong'];free=[a for a in w['lower'] if scores[a]>0];chosen=strong
            if scores[strong]<=0 and free:
                u=w['inputs']; inputs=dict(lower=free,projected={int(k):v for k,v in u['projected'].items()},margins={int(k):v for k,v in u['margins'].items()}); chosen=rule_choice(inputs,np.asarray(w['base_logits']),True)
            src=w['branches'][str(strong)]; alt=w['branches'][str(chosen)]
            item=dict(seed=w['seed'],step=w['step'],strong=strong,chosen=chosen,changed=strong!=chosen,base=src,alt=alt,gaps=scores)
            items.append(item)
            if item['changed']:
                kind='gain' if alt['joint'] and not src['joint'] else 'loss' if src['joint'] and not alt['joint'] else 'same'
                key=('validation' if held(w['seed']) else 'fit')+'_'+kind
                examples.setdefault(key,[])
                if len(examples[key])<4:
                    def short(a,b):return dict(a=a,gap=round(scores[a],5),joint=b['joint'],actual=b['actual'],alive=b['alive4'],hp4=b['hp4'],win=b['outcome']=='win',distance=dist[f"{w['seed']}:{w['step']}:{a}"]['physical_distance'])
                    examples[key].append(dict(seed=w['seed'],step=w['step'],strong=short(strong,src),alternative=short(chosen,alt)))
    subsets={'all':items,'fit':[z for z in items if not held(z['seed'])], 'validation':[z for z in items if held(z['seed'])]}
    ret={}
    for k,v in subsets.items():ret[k]=dict(all=evaluate(v),changed=evaluate([r for r in v if r['changed']]))
    result={'assumption':'Only if current strong direction swept forward ally-disk gap <=0 and another legal improving direction has gap>0: select among all such clear improving directions by the existing strong rule (minimum projected coverage, geometric original target reach on ties, then frozen walker logits). Natural rich-state decision outcomes, same downstream controller. No fitting, parameters or use of external confirmation. Unknown exposure remains not confirmed; death at fixed fourth decision, losses positive.', 'results':ret,'examples':examples}
    with (HERE/'clear_route.json').open('x') as f:json.dump(result,f,allow_nan=False,indent=2);f.write('\n')
    for k,z in ret.items():
        c=z['changed']['counts'];print(k,c)

if __name__=='__main__':run()
