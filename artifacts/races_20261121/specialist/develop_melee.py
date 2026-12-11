from concurrent.futures import ProcessPoolExecutor
from formal import native,HERE,process
if __name__=='__main__':
    arms=['melee_once','melee_clear','melee_close']
    for a in arms:
        f=HERE/'melee_contact.py';pins={**native.read(native.arm_path('blend'))['sources'],**native.frozen(f)}
        native.write(native.arm_path(a),dict(module=str(f.relative_to(HERE.parents[2])),variant=a,sources=pins))
    jobs=[]
    for split,start,end in [('D',1,40),('V',1,60)]:
        for i,ep in enumerate(native.read(native.manifest(split))['episodes'][start-1:end],start):
            if 'zealot' in ep['episode_config']['team_gen']['ally_team']:jobs.extend((split,a,i) for a in arms)
    with ProcessPoolExecutor(4) as pool:list(pool.map(process,jobs,chunksize=1))
