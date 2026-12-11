from persistent import job,ProcessPoolExecutor
from experiment import HERE,native
from assess import game
if __name__=='__main__':
 jobs=[]
 for s in ('D','V'):
    m=native.read(native.manifest(s))
    for i,ep in enumerate(m['episodes'],1):
        team=ep['episode_config']['team_gen']['ally_team']
        if team.count('stalker')<3 or 'colossus' in team:continue
        jobs.extend((s,a,i) for a in ('one_openlane','one_unblock','one_fan'))
 with ProcessPoolExecutor(6) as pool:
    for _ in pool.map(job,jobs):pass
 print('single-decision branch opportunities',len(jobs),flush=True)
