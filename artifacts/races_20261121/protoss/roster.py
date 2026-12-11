from persistent import job,ProcessPoolExecutor
from experiment import HERE,native
import sys
if __name__=='__main__':
 splits,arms,workers,minimum=sys.argv[1:];jobs=[]
 for s in splits.split(','):
    m=native.read(native.manifest(s))
    ids=[i for i,x in enumerate(m['episodes'],1) if x['episode_config']['team_gen']['ally_team'].count('stalker')>=int(minimum) and 'colossus' not in x['episode_config']['team_gen']['ally_team']]
    jobs.extend((s,a,i) for i in ids for a in arms.split(','))
    print(s,len(ids),'of',len(m['episodes']),flush=True)
 with ProcessPoolExecutor(int(workers)) as pool:
    for _ in pool.map(job,jobs):pass
 print(len(jobs),'verified',flush=True)
