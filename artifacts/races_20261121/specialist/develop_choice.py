from concurrent.futures import ProcessPoolExecutor
from formal import native,HERE,process
if __name__=='__main__':
    arms=['first_choice','each_choice']
    for a in arms:
        f=HERE/'choice_model.py';pins=native.read(native.arm_path('blend'))['sources'].copy()
        for p in [f,HERE/'feedback_gate.py',HERE/'choice_model.json']:pins.update(native.frozen(p))
        native.write(native.arm_path(a),dict(module=str(f.relative_to(HERE.parents[2])),variant=a,sources=pins))
    jobs=[('V',a,i) for i,ep in enumerate(native.read(native.manifest('V'))['episodes'],1) if 'stalker' in ep['episode_config']['team_gen']['ally_team'] for a in arms]
    with ProcessPoolExecutor(4) as pool:list(pool.map(process,jobs,chunksize=1))
