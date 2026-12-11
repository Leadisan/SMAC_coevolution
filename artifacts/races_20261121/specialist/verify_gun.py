from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from formal import native,HERE,process
if __name__=='__main__':
    arms=['first_gun_only','omit_first_gun'];f=HERE/'gun_pulse.py'
    for a in arms:
        pins={**native.read(native.arm_path('blend'))['sources'],**native.frozen(f)}
        native.write(native.arm_path(a),dict(module=str(f.relative_to(HERE.parents[2])),variant=a,sources=pins))
    ids=[8,45,89,92];jobs=[('V',a,i) for i in ids for a in arms]
    with ProcessPoolExecutor(2) as pool:list(pool.map(process,jobs))
    rows=[]
    for i in ids:
        outcomes={};traces={}
        for a in ['archive','blend']+arms:
            h=native.home('V',a,i);d=h/str(native.read(h/'completion.json')['attempt'])
            outcomes[a]=native.read(d/'result.json')['episode']['outcome']
            with gzip.open(d/'trace.jsonl.gz','rt') as file:traces[a]=[json.loads(v) for v in file]
        t=next(k for k,(x,y) in enumerate(zip(traces['archive'],traces['blend'])) if x['actions']!=y['actions'])
        assert all(traces[a][j]['before']==traces['archive'][j]['before'] for a in arms+['blend'] for j in range(t+1))
        ids2=[b for b,(x,y) in enumerate(zip(traces['archive'][t]['actions'],traces['blend'][t]['actions'])) if x!=y]
        assert len(ids2)==1
        actor='u'+str(ids2[0])
        shots={}
        for a,trace in traces.items():
            cd=[]
            for j in range(t,min(t+5,len(trace))):
                if actor not in trace[j]['allies']:break
                cd.append(trace[j]['allies'][actor][4])
            shots[a]=dict(cooldown=cd,releases=sum(cd[j+1]>cd[j] for j in range(len(cd)-1)))
        rows.append(dict(development_scene=i,first_step=traces['archive'][t]['step'],actor=actor,outcomes=outcomes,shot_evidence=shots))
    native.write(HERE/'gun_single_order_credit.json',dict(selection='All V opening wins/draw/loss flips, comparing archive and its Colossus ready-window rule. These four retrospectively selected cases test mechanism only.',rows=rows))
