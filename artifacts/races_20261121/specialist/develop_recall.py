from concurrent.futures import ProcessPoolExecutor
import math
from formal import native,HERE,process
if __name__=='__main__':
    arms=['recall_fire','recall_run','recall_escort']
    for a in arms:
        f=HERE/'recall.py';sources={**native.read(native.arm_path('blend'))['sources'],**native.frozen(f)}
        native.write(native.arm_path(a),dict(module=str(f.relative_to(HERE.parents[2])),variant=a,sources=sources))
    jobs=[]
    for split in ['V','D','T']:
        for i,ep in enumerate(native.read(native.manifest(split))['episodes'],1):
            t=ep['episode_config']
            pos=t['ally_start_positions']['item']
            if 'colossus' in t['team_gen']['ally_team'] and max(math.dist(p,q) for p in pos for q in pos)>6:
                jobs.extend((split,a,i) for a in arms)
    with ProcessPoolExecutor(6) as pool:list(pool.map(process,jobs,chunksize=1))
