from study import *
if __name__=='__main__':
 jobs=[]
 for i in range(1,225):
    for s in ('arch_D','arch_V','arch_X','arch_Y','learn','check','fresh'):
        m=native.read(native.manifest(s))['episodes']
        if i>len(m):continue
        ep=m[i-1]['episode_config'];team=ep['team_gen']['ally_team'];pts=ep['ally_start_positions']['item']
        if 'colossus' not in team and team.count('stalker')>=4 and max(math.dist(p,q) for p in pts for q in pts)>6:jobs.extend((s,a,i) for a in ('protected_quorum','lure_hold','lure_pulse'))
 print('eligible scenes',len(jobs)//3,flush=True);run(jobs,5)
