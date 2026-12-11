from summary import P,rows,gettrace,features
from audit_results import compare
from terminal_effects import window
import json
def audit(arm,n):
    ids=[i for i in range(1,97) if any(sum(v[0]!=54 for v in r['allies'].values())==n and any(v[0]!=54 for v in r['enemies'].values()) for r in gettrace('R1','champ',i))]
    m=compare('R1',arm,'champ',ids)
    records=[];total={}
    for q in m['episodes']:
        if q['diff'] is None:continue
        j=q['diff'];i=q['scene'];a=gettrace('R1','champ',i);b=gettrace('R1',arm,i)
        assert sum(v[0]!=54 for v in a[j-1]['allies'].values())==n
        w=[window(t,j) for t in (a,b)];records.append(dict(scene=i,seed=q['seed'],step=j,old_outcome=q['before'],new_outcome=q['after'],windows=w))
        for k in w[0]:
            if k not in total:total[k]=[0.,0.]
            for z in range(2):total[k][z]+=w[z][k]
    return dict(eligible=len(ids),structurally_identical_other=96-len(ids),paired=m['stats']['all'],summed_windows=total,examples=records)
if __name__=='__main__':
    out={a:audit(a,n) for a,n in [('solo_hold',1),('pair_only',2)]}
    (P/'R1_endgames.json').write_text(json.dumps(out,indent=2));print({k:q['paired'] for k,q in out.items()})
