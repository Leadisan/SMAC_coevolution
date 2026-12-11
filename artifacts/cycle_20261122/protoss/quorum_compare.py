"""First-proposal gate chooses between fully replayed branches; no trajectory splicing."""
from audit import *
from collections import Counter
def run_split(s):
 m=native.read(native.manifest(s));c=Counter();records=[]
 for i,ep in enumerate(m['episodes'],1):
    natural=ep['episode_config']['team_gen']['ally_team']
    old=archived(s[5:],i,'expanded',True) if s.startswith('arch_') else fetch(s,NONGIANT,i,True)
    val=fetch(s,'pair_release',i,True)
    if not old or not val:continue
    oe,ot=old;ve,vt=val;assert oe['initial_state_sha256']==ve['initial_state_sha256']
    first=next((r for r in vt if 'features' in r.get('tactic',{})),None);allow=first and first['tactic']['features']['targeted']>=2
    target=ve if allow else oe;b=oe['outcome']=='win';w=target['outcome']=='win';c.update(n=1,old=int(b),new=int(w),gain=int(w>b),loss=int(w<b),called=int(bool(allow)))
    direct=fetch(s,'quorum_first',i,True)
    if direct:
        actual,trajectory=direct;chosen=vt if allow else ot
        assert actual['outcome']==target['outcome'] and len(trajectory)==len(chosen) and all(x['before']==y['before'] and x['actions']==y['actions'] for x,y in zip(trajectory,chosen));c['direct']+=1
    records.append(dict(i=i,allow=bool(allow),old=oe['outcome'],new=target['outcome'],evidence=first['tactic'] if first else {}))
 return dict(c),records
if __name__=='__main__':
 for s in sys.argv[1].split(','):
    c,r=run_split(s);print(s,c)
