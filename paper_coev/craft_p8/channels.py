"""T = tactical deployment of existing programs and action priority. D = new learnable primitives."""
from programs import *
def node(arm,r):
    if r==1:return 'init1'
    if r==2 and arm!='open':return 'joint2'
    return arm+str(r)
def calls():
    return [('f11',1),('f11',2),('open',2)]+[(a,3)for a in PLAN if a!='f00']
def bits(a,r):
    return (False,True) if r==1 else ((a[1]=='1',a[2]=='1')if a in FACTOR else (True,True))
def blank():return dict(route=[],priority=[])
def apply_plan(old,tactics,plan,t,d):
    lib=extend(old,dict(invent=plan['invent']if d else [],revise=[]))
    return lib,({k:plan[k]for k in ['route','priority']}if t else tactics)
def deploy(bank,tactics,d,n):
    b,g=basis(bank,d,n)
    env=dict(d,a=np.arange(len(ACT),dtype='f')[None,None,:])
    gains={v['name']:v['scale']for v in tactics['route']}
    col=0
    for v in bank:
        m=col+len(v['features'])
        if v['name']in gains:
            b[...,col:m]*=expr(gains[v['name']],env).clip(0,2)[...,None]
        col=m
    pref=np.zeros(b.shape[:3],np.float32)
    for v in tactics['priority']:
        pref+=(expr(v['when'],d)>0)*expr(v['score'],env)
    return np.concatenate([b,pref.clip(-1.25,1.25)[...,None]],-1),g
def check_tactics(bank,tac):
    names=[v['name']for v in tac['route']]
    if len(names)!=len(set(names))or not set(names)<={v['name']for v in bank}:raise ValueError('unknown or repeated skill')
    for p in tac['priority']:
        if not any(isinstance(n,ast.Name) and n.id=='a'for n in ast.walk(parse(p['score']))):raise ValueError('score needs action')
    f=np.random.default_rng(117).integers(0,4,size=(16,len(NAMES)))
    deploy(bank,tac,settings(f,3,vars_at(f,'i_'),np.zeros((16,3),'f')),16)
