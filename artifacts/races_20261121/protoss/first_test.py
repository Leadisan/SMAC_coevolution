from persistent import job,ProcessPoolExecutor
from experiment import native
jobs=[]
for s in ('D','V'):
 m=native.read(native.manifest(s))
 for i,ep in enumerate(m['episodes'],1):
    team=ep['episode_config']['team_gen']['ally_team']
    if team.count('stalker')>=3 and 'colossus' not in team:
        jobs.extend((s,a,i) for a in ('first_shot','close_shot'))
if __name__=='__main__':
 with ProcessPoolExecutor(6) as pool:
    for _ in pool.map(job,jobs):pass
 print('complete',len(jobs),flush=True)
