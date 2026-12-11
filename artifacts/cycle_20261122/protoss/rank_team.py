"""Dispatch-equivalent dev scores; all selected branches are actual opposing native episodes."""
from audit import *
from teamwork import scattered,arm_branch
from collections import Counter
def score(s,wide_arm,normal,reference):
 m=native.read(native.manifest(s));q=Counter();pairs=[]
 for i,ep in enumerate(m['episodes'],1):
    info=ep['episode_config'];t=info['team_gen']['ally_team'];pts=info['ally_start_positions']['item'];w='colossus' not in t and t.count('stalker')>=4 and max(math.dist(p,k) for p in pts for k in pts)>6
    arm=wide_arm if w else normal
    def get(a):
        return archived(s[5:],i,'expanded' if a==NONGIANT else 'original') if s[:5]=='arch_' and a in (NONGIANT,BASE) else fetch(s,a,i)
    e=get(arm);b=get(reference)
    if (not e) and arm in ('protected_shot','pair_release','rare_retap') and 'stalker' not in t:e=get(NONGIANT)
    if not e or not b:continue
    assert e['initial_state_sha256']==b['initial_state_sha256'] and e['sc2_seed']==b['sc2_seed']==ep['sc2_seed']
    x=e['outcome']=='win';y=b['outcome']=='win';q.update(n=1,b=int(y),wins=int(x),gain=int(x>y),loss=int(x<y))
    pairs.append(dict(i=i,wide=w,used=arm,base=b['outcome'],candidate=e['outcome']))
 return dict(q),pairs
if __name__=='__main__':
 for s in sys.argv[1].split(','):
    print(s)
    for w in sys.argv[2].split(','):
        for a in sys.argv[3].split(','):print(w,a,score(s,w,a,sys.argv[4])[0])
