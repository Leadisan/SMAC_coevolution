from summary import P,rows,gettrace,features
from audit_results import compare
from terminal_effects import window
from collections import Counter
import json
def study(st,ids,arm,baseline):
    result=compare(st,arm,baseline,ids)
    agg=Counter();records=[]
    for row in result['episodes']:
        i=row['scene'];j=row['diff']
        if j is None:continue
        t,u=gettrace(st,baseline,i),gettrace(st,arm,i);k=j-1
        changes=[a for a,(x,y) in enumerate(zip(t[k]['actions'],u[k]['actions'])) if x!=y]
        acts=[]
        for ac in changes:
            a='u'+str(ac)
            if t[k]['allies'][a][0]==54:continue
            def seq(fr):
                d=[]
                for frame in fr[k:k+5]:
                    if a not in frame['allies']:break
                    d.append(frame['allies'][a][3])
                return [right>max(0,left-8)+.5 for left,right in zip(d,d[1:])]
            x,y=seq(t),seq(u);n=min(len(x),len(y))
            agg['first_difference_actors']+=1;agg['observed_next']+=n>=1
            if n:agg['next_control']+=x[0];agg['next_new']+=y[0]
            if n==4:agg['complete_four']+=1;agg['four_control']+=sum(x);agg['four_new']+=sum(y)
            acts.append(dict(actor=a,control=t[k]['actions'][ac],new=u[k]['actions'][ac],control_fire=x,new_fire=y))
        records.append(dict(episode=i,seed=row['seed'],step=j,actions=acts,old=row['before'],new=row['after'],control_window=window(t,j),new_window=window(u,j)))
    return dict(whole=result['stats']['all'],local=agg,first_changes=records)
if __name__=='__main__':
    ids=[i for i in range(1,97) if features(gettrace('R1','champ',i)[0])['med']]
    ss={}
    for arm,b in [('fire_trial','champ'),('fire_once','champ'),('fire_trial','fire_once')]:
        ss[arm+'_'+b]=study('R1',ids,arm,b)
    (P/'R1_repeated_vs_single.json').write_text(json.dumps(ss,indent=2));print({a:q['whole'] for a,q in ss.items()})
