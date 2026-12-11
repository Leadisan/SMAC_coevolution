"""Finish the previously opened independent development and role comparisons."""
from concurrent.futures import ProcessPoolExecutor
import math
from formal import native,process
if __name__=='__main__':
    jobs=[('T','formation_switch',i) for i in range(1,97)]
    for i,e in enumerate(native.read(native.manifest('V'))['episodes'],1):
        cfg=e['episode_config'];pos=cfg['ally_start_positions']['item']
        if 'colossus' not in cfg['team_gen']['ally_team'] or max(math.dist(p,q) for p in pos for q in pos)<=6:continue
        jobs.extend(('V',a,i) for a in ('lead','lead_guard','opposite','fixed_battery','mobile_battery','stage_battery'))
    jobs=[job for job in jobs if not (native.home(*job)/'completion.json').exists()]
    with ProcessPoolExecutor(8) as pool:list(pool.map(process,jobs,chunksize=1))
    print('Completed pending development comparisons:',len(jobs))
