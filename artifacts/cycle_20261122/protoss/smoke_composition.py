from study import *
from rank_team import *
if __name__=='__main__':
 a=sys.argv[1];role,normal=sys.argv[2:4];jobs=[('learn',a,i) for i in [2,10,15,20]];run(jobs,4)
 m=native.read(native.manifest('learn'))
 for s,_,i in jobs:
    ep=m['episodes'][i-1]['episode_config'];t=ep['team_gen']['ally_team'];p=ep['ally_start_positions']['item'];wide=t.count('stalker')>=4 and 'colossus' not in t and max(math.dist(x,y) for x in p for y in p)>6;b=role if wide else normal
    if not fetch(s,b,i):job((s,b,i))
    o,ot=fetch(s,b,i,True);n,nt=fetch(s,a,i,True);assert all(x['actions']==y['actions'] and x['before']==y['before'] for x,y in zip(ot,nt)) and len(ot)==len(nt) and n['outcome']==o['outcome'];print('MATCH',i,b,n['outcome'],len(nt))
