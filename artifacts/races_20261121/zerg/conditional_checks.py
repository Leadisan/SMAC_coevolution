"""Verify that a blocked conditional skill caused zero changes in every unaffected held-out case."""
from analyze import *
from collections import Counter
from scenario_effect import audit
def check(s,ref,new,inactive):
    old=get(s,ref);candidate=get(s,new)
    if len(old)!=300 or len(candidate)!=300:return
    same=Counter();discrep=[]
    for i in sorted(old):
        t=trace(s,ref,i);init0=init(t);u=trace(s,new,i);inact=inactive(init0)
        actual=next((q[0] for q,w in zip(t,u) if q[3]!=w[3]),None);key='inactive' if inact else 'eligible';same[(key,'all')]+=1
        identical=(len(t)==len(u) and all(x[1:4]==y[1:4] for x,y in zip(t,u)) and old[i]['outcome']==candidate[i]['outcome'])
        if identical:same[(key,'identical')]+=1
        if actual is not None:same[(key,'changed')]+=1
        if inact and not identical:discrep.append(i)
    out=dict(split=s,reference=ref,candidate=new,group_counts={str(k):v for k,v in same.items()},inactive_mismatches=discrep);assert not discrep,discrep
    (HERE/f'conditional_{s}.json').write_text(json.dumps(out,indent=2));return out
if __name__=='__main__':
    print(check('testC','forecast','screen_snipe',lambda c:c['bane']==0))
    print(check('testD','screen_snipe','split_new',lambda c:c['compact']))
