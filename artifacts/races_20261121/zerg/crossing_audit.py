from analyze import *
from collections import Counter
import random
def info():
    names=['tree1','opening_native','opening_wing','screen_snipe','crossplan_native','crossplan_wing'];ds=[get('devC',k) for k in names]
    ids=sorted(set.intersection(*(set(x) for x in ds)) & set(range(24)));rows={};rng=random.Random(3405)
    for i,k in enumerate(('native','wing'),1):
        v=[[int(ds[j][n]['outcome']=='win') for j in (0,i,3,3+i)] for n in ids]
        d=[(b[3]-b[2])-(b[1]-b[0]) for b in v]
        vals=sorted(sum(rng.choices(d,k=len(d)))/len(d) for _ in range(8000)) if d else []
        s0=[sum(b[j] for b in v) for j in range(4)]
        rows[k]=dict(n=len(v),old_upper_old_lower=s0[0],new_upper_old_lower=s0[1],old_upper_new_lower=s0[2],new_upper_new_lower=s0[3],interaction_wins=sum(d),paired_bootstrap_interval=[vals[199],vals[7799]] if vals else None)
    p=HERE/'crossing_devC_audit.json';p.write_text(json.dumps(rows,indent=2));return rows
if __name__=='__main__':print(info())
