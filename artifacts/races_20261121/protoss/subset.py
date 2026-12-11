"""Exact initial public composition eligibility; all skipped layouts run incumbent by construction."""
from persistent import job,ProcessPoolExecutor
from experiment import HERE,native
import sys
if __name__=='__main__':
 s,arms,workers=sys.argv[1:];m=native.read(native.manifest(s))
 ids=[]
 for i,x in enumerate(m['episodes'],1):
    types=x['episode_config']['team_gen']['ally_team']
    if types.count('stalker')>=3 and 'colossus' not in types:ids.append(i)
 jobs=[(s,a,i) for i in ids for a in arms.split(',')]
 print('eligible starting roster',len(ids),'of',len(m['episodes']),flush=True)
 with ProcessPoolExecutor(int(workers)) as pool:
    for _ in pool.map(job,jobs):pass
 print('complete',len(jobs),flush=True)
