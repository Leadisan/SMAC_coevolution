from pathlib import Path
import hashlib,json,sys,numpy as np,time,os
S=Path(__file__).resolve().parent
Z=S.parent/'runs'/'smac_p6'
SEEDS=[27101,27102,27103,27104]
ARMS=['00','01','10','11','ppo']
N=8
H=64
BATCHES=8
DEV=24
TEST=80
def ck(s):return S.parent/f'runs/bicoskill_v15_gpt/seed_{[8100,8200,8300,8100][SEEDS.index(s)]}/arm_geneq/ppo_580k/model_final.pt'
def read(p):return json.loads(p.read_text())
def save(p,o):
    p.parent.mkdir(exist_ok=True,parents=True)
    q=p.with_suffix('.new')
    q.write_text(json.dumps(o,indent=1,allow_nan=False,ensure_ascii=False))
    q.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def key(a,r):
    if not r:return 'base'
    if a=='ppo':return 'ppo'+str(r)
    return ['','init1','b'+a[0]+'2','b'+a+'3'][r]
def path(s):return Z/str(s)
def panel(seed):
    rng=np.random.default_rng(seed)
    wide=bool(seed%2)
    team=rng.permutation(['stalker']*2+['zealot']*3).tolist()
    cy=rng.uniform(13,19)
    # Two subgroups of size 2+3. Change separation without changing the opponent roster.
    for _ in range(500):
        y=cy+np.array([-1,-1,1,1,1])*rng.uniform(*( (6,10) if wide else (1.5,3.5)))+rng.uniform(-2,2,5)
        xy=np.stack((rng.uniform(4,13,5),y),-1)
        if (np.linalg.norm(xy[:,None]-xy,axis=-1)+np.eye(5)*5).min()>1.6:break
    else:raise RuntimeError
    return dict(seed=seed,ally_team=team,enemy_team=team,ally_start_positions=xy.tolist(),
        enemy_start_positions=(xy*[-1,1]+[32,0]).tolist(),meta=dict(seed=seed,wide=wide))
def reset(vec,ids,seeds,strict):
    for i,k in zip(ids,seeds):vec.parents[i].send(('eval_reset',(panel(k),strict)))
    rows=[vec.parents[i].recv() for i in ids]
    for (o,st,av,m),k in zip(rows,seeds):
        assert m['seed']==k and o.shape==(5,92)
        assert np.array_equal(o[:,-3:].sum(0),[2,3,0])
        assert np.array_equal(st[40:75].reshape(5,7)[:,-3:].sum(0),[2,3,0]),st[:75]
    return rows
