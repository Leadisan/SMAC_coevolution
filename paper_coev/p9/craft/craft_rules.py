from programs import *
from contract import blank
def deploy(lib,tac,d,n):
    b,g=basis(lib,d,n)
    env=dict(d,a=np.arange(12,dtype='f')[None,None,:])
    routing={v['name']:v['scale'] for v in tac['route']}
    edits={v['name']:v['gate']for v in tac['revise_gate']}
    j=0
    for skill in lib:
        name=skill['name'];m=j+len(skill['features'])
        if name in edits:
            ex=np.broadcast_to(expr(edits[name],d)>0,(n,3,1))
            for col,z in enumerate(skill['features'],j):b[...,col]=ex*expr(z,env).clip(-1,1)
        if name in routing:b[...,j:m]*=expr(routing[name],env).clip(0,2)[...,None]
        j=m
    pref=np.zeros(b.shape[:3],np.float32)
    for q in tac['priority']:pref+=(expr(q['when'],d)>0)*expr(q['score'],env)
    return np.concatenate([b,pref.clip(-.85,.85)[...,None]],-1),g
def check(lib,tac,field,item):
    if field=='invent':
        validate(extend(lib,dict(invent=tac[field],revise=[])))
        return
    if field in ['route','revise_gate']:
        names=[h['name'] for h in tac[field]]
        assert len(set(names))==len(names) and set(names)<={h['name']for h in lib}
    if field=='priority':assert any(isinstance(v,ast.Name)and v.id=='a'for v in ast.walk(parse(item['score'])))
    f=np.random.default_rng(117).integers(0,4,(16,len(NAMES)))
    deploy(lib,tac,settings(f,3,vars_at(f,'i_'),np.zeros((16,3),'f')),16)
