from history import *
from enemy_turns import propose
from collections import Counter
if __name__=='__main__':
 stats=Counter();examples=[]
 for s,i,(ep,tr) in allrows(full=True):
    for r in tr:
        m=propose(r,r['actions'],'turn_focus')
        if not m:continue
        stats[(s,ep['outcome'])]+=1;examples.append(dict(s=s,i=i,t=r['step'],outcome=ep['outcome'],proposal=m));break
 print(stats);(HERE/'reports'/'return_fire_opportunities.json').write_text(json.dumps(examples,indent=1)+'\n')
