from pathlib import Path
import hashlib,json,sys,numpy as np,time,os
S=Path(__file__).resolve().parent
Z=S.parent/'runs'/'smac_p7'
SEEDS=list(range(29101,29109))
ARMS=['00','01','10','11','open','early','ppo']
N=8
H=64
BATCHES=8
DEV=16
TEST=80
def ck(s):return S.parent/f'runs/bicoskill_v15_gpt/seed_{[8100,8200,8300,8100,8200,8300,8100,8200][SEEDS.index(s)]}/arm_geneq/ppo_580k/model_final.pt'
def read(p):return json.loads(p.read_text())
def save(p,o):
    p.parent.mkdir(exist_ok=True,parents=True)
    q=p.with_suffix('.new')
    q.write_text(json.dumps(o,indent=1,allow_nan=False,ensure_ascii=False))
    q.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
OOD=40
DEVFIRST=7110000
IDFIRST=7210000
SHIFT=7310000
def trainseed(s,r):return 8100000+SEEDS.index(s)*100000+r*20000
def key(a,r):
    if not r:return 'base'
    if a=='ppo':return 'ppo'+str(r)
    if r==1:return 'init1'
    if a=='early'and r==2:return '112'
    return a+str(r)
def node(a,r):
    if r==1:return 'init1'
    if r==2 and a!='open':return 'joint2'
    return a+str(r)
def calls():
    return [('11',1),('11',2),('open',2)]+[(a,3)for a in ARMS[:-1]]
def bits(a,r):
    if r==1:return False,True
    if a in ('early','open'):return True,True
    return a[0]=='1',a[1]=='1'
def tasks():
    known=set()
    for r in (1,2,3):
        for a in ARMS:
            k=key(a,r)
            if k not in known:yield a,r,k
            known.add(k)
def path(s):return Z/str(s)
def panel(k):
    rng=np.random.default_rng(k)
    far=k%4>=2
    v='stalker' if k%2==0 else 'zealot'
    ood=SHIFT<=k<SHIFT+OOD
    roster=['stalker']*(3 if ood else 2)+['zealot']*(2 if ood else 3)
    enemy=roster.copy()
    roster.remove(v)
    enemy.remove('zealot');enemy.remove('stalker')
    cy=rng.uniform(12.5,19.5)
    side=rng.choice([-1,1])
    lead=np.array([rng.uniform(14,15),cy])
    center=np.array([3.5 if far else 5.6,cy+side*rng.uniform(*( (7,9)if far else (1.2,3.2)))])
    for _ in range(1000):
        rear=center+rng.uniform([-1.5,-2.6],[1.5,2.6],(4,2))
        gap=np.linalg.norm(rear-lead,axis=1).min()
        if (gap<11.0 if far else not (7.2<gap<9.5)):continue
        if (np.linalg.norm(rear[:,None]-rear,axis=2)+5*np.eye(4)).min()>1.55:break
    else:raise ValueError(k)
    back=cy-side*rng.uniform(1,5)
    e=np.array([[18.6,cy-1.25],[18.6,cy+1.25],[26,back],[28,back+2.4],[28,back-2.4]])+rng.uniform(-.4,.4,(5,2))
    return dict(seed=k,ally_team=[v]+rng.permutation(roster).tolist(),enemy_team=['stalker','zealot']+rng.permutation(enemy).tolist(),
        ally_start_positions=np.vstack((lead,rear)).tolist(),enemy_start_positions=e.tolist(),meta=dict(seed=k,far=far,vanguard=v,shift=ood))
def reset(vec,start):
    for i,c in enumerate(vec.parents):c.send(('eval_reset',(panel(start+i),True)))
    rows=[c.recv() for c in vec.parents]
    for k,(o,state,av,m)in enumerate(rows,start):
        assert m['seed']==k and o.shape==(5,92) and state.shape==(130,) and av.shape==(5,11)
        expected=[3,2,0]if m['shift']else[2,3,0]
        assert np.array_equal(o[:,-3:].sum(0),expected) and np.array_equal(state[40:75].reshape(5,7)[:,-3:].sum(0),expected)
        pos=o[:,87:89]*32
        i=int(pos[:,0].argmax())
        assert ((pos[:,0]>12).sum()==1)and o[i,89+int(m['vanguard']=='zealot')]==1
        gap=float(np.linalg.norm(pos-pos[i],axis=1)[np.arange(5)!=i].min())
        assert (gap>10.5 if m['far']else 6.7<gap<10)
        assert (o[i,4:49].reshape(5,9)[:,4]>0).sum()>=2
        m.update(slot=i,initial_gap=gap)
    return [np.stack(v) for v in list(zip(*rows))[:3]]+[list(t[-1]for t in rows)]
