from study import *
if __name__=='__main__':
 jobs=[]
 for i in range(1,49):
    for s in ('learn','fresh'):
        e=native.read(native.manifest(s))['episodes'][i-1]
        if e['episode_config']['team_gen']['ally_team'].count('stalker')>=2:jobs.extend((s,a,i) for a in ('protected_quorum','cool_commit','cool_pulse'))
 run(jobs,6)
