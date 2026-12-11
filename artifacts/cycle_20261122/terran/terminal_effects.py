"""Counterfactual whole-game and eight-step exchange evidence after a common prefix."""
from audit_results import compare
from summary import P,gettrace,rows
from collections import Counter
from statistics import mean
import json

def opportunity(frame,ground_count):
    return sum(u[0]!=54 for u in frame['allies'].values())==ground_count and any(v[0]!=54 for v in frame['enemies'].values())

def window(trace,step,width=8):
    start=step-1
    sample=trace[start:start+width+1]
    own=enemy=shots=0
    for left,right in zip(sample,sample[1:]):
        for k,v in left['allies'].items():
            next_unit=right['allies'].get(k)
            own+=max(0,v[2]-(next_unit[2] if next_unit else 0))
            if next_unit and v[0]!=54:shots+=next_unit[3]>max(0,v[3]-8)+.25
        for k,v in left['enemies'].items():
            if k in right['enemies']:enemy+=max(0,v[2]-right['enemies'][k][2])
    return {'steps':max(0,len(sample)-1),'own_loss':own,'visible_enemy_loss':enemy,'own_shots_from_cooldown':shots}

def study(arm,ground_count,n):
    panel='D2';base='gate';cs=compare(panel,arm,base,list(range(1,n+1)))
    total=Counter();data=[]
    for row in cs['episodes']:
        i=row['scene'];old=gettrace(panel,base,i);new=gettrace(panel,arm,i);aff=row['diff']
        total['eligible']+=any(opportunity(t,ground_count) for t in old)
        if aff is None:continue
        assert opportunity(old[aff-1],ground_count)
        oldw,neww=window(old,aff),window(new,aff)
        for k in oldw:
            total['base_'+k]+=oldw[k];total['new_'+k]+=neww[k]
        data.append(dict(episode=i,step=aff,before=row['before'],after=row['after'],control=oldw,candidate=neww))
    return dict(stats=cs['stats']['all'],observed=total,first_divergences=data,
                convention='Up to 8 following observed transitions, terminal state after last SC2 action is not in trace. Own loss includes confirmed ally deaths. Visible enemy damage counts only consecutive shared-visible IDs; excludes loss across disappearance. Increases in own cooldown beyond expected eight-loop decay are a shot proxy. Healing can cancel damage within one sample.')
if __name__=='__main__':
    import sys
    n=int(sys.argv[1])
    out={a:study(a,c,n) for a,c in [('solo',1),('pair',2)]}
    (P/f'D2_endgame_{n}.json').write_text(json.dumps(out,indent=2))
    for a,r in out.items():print(a,r['stats'],r['observed'])
