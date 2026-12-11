from assess import HERE,game
from experiment import native
from collections import Counter
from math import comb
import json,sys

def run(s):
    ids=native.read(HERE/f'{s}_support_freeze.json')['scenes'];cases=[]
    for i in ids:
        x=game(s,'learned_cover',i,True);y=game(s,'supported_cover',i,True)
        if not x or not y:continue
        a,old=x;b,new=y;assert a['initial_state_sha256']==b['initial_state_sha256'];step=None;feat=None
        for orig,cand in zip(old,new):
            assert orig['before']==cand['before'] and orig['p0']==cand['p0'] and orig['masks']==cand['masks']
            if orig['actions']!=cand['actions']:
                step=orig['step'];feat=cand['tactic']['features'];assert feat['own_cd']<=8 and 1<=feat['available_support']<=2 and feat['giants']==0;break
        if step is None:assert a['outcome']==b['outcome'] and len(old)==len(new)
        cases.append(dict(scene=i,seed=a['sc2_seed'],incumbent=a['outcome'],candidate=b['outcome'],acted=step,condition=feat))
    n=len(cases);g=sum(r['incumbent']!='win' and r['candidate']=='win' for r in cases);l=sum(r['incumbent']=='win' and r['candidate']!='win' for r in cases);report=dict(expected=len(ids),finished=n,gains=g,losses=l,same=n-g-l,incumbent_wins=sum(r['incumbent']=='win' for r in cases),candidate_wins=sum(r['candidate']=='win' for r in cases),draws=sum(r['candidate']=='draw' for r in cases),actions_changed=sum(r['acted'] is not None for r in cases),paired_exact_p=min(1.,2*sum(comb(g+l,j) for j in range(min(g,l)+1))/2**(g+l)),cases=cases)
    if n==len(ids):(HERE/'reports'/f'{s}_nongiant_cover.json').write_text(json.dumps(report,indent=1)+'\n')
    return report
if __name__=='__main__':
 for s in sys.argv[1:] or ('X','Y'):
    r=run(s);print(s,{k:v for k,v in r.items() if k!='cases'})
