from persistent import job,ProcessPoolExecutor
from experiment import native,HERE
from assess import game
import math
jobs=[]
for s in ('D','V'):
 m=native.read(native.manifest(s))
 for i,ep in enumerate(m['episodes'],1):
    us=ep['episode_config']['team_gen']['ally_team'];pos=ep['episode_config']['ally_start_positions']['item']
    if us.count('stalker')<4 or 'colossus' in us or max(math.dist(p,q) for p in pos for q in pos)<6: continue
    for arm in ('pair_hold','pair_push','pair_feint'):jobs.append((s,arm,i))
if __name__=='__main__':
 with ProcessPoolExecutor(3) as pool:
    for _ in pool.map(job,jobs):pass
 print('complete',len(jobs),flush=True)
