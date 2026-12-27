"""P5 statistical miner and held-out-episode cross-prediction scoring. No environment trials."""
from programs import *
DIAG=[]
def legal_at(f):
    def col(i):return f[...,i]>0
    wood,iron,fw,mi,cut,win,rw,ri=map(col,range(17,25))
    bench,mw,pick,req,fc=map(col,range(45,50))
    ready,mobile=map(col,(53,54))
    need=~(mw|pick)
    recipient=req&need
    z=np.zeros_like(win)
    u=~z
    def row(move,harvest,extra):
        return np.stack([u]+[move]*4+[harvest]+extra,-1)
    m=np.stack([row(u,col(13)&~cut,[~wood&~rw,~iron&~ri,z,wood&iron&col(16),wood&recipient,z]),
                row(~fc&ready,col(14)&~fc&ready,[z,z,rw&fw&~wood,z,fw&recipient,z]),
                row(~mi&~iron&mobile,col(15)&~mi&~iron&pick,[need&~req,z,ri&mi&~iron,z,z,mw&~pick&bench])],-2)
    m[...,1:]&=~win[...,None,None]
    return m
def outcome(f):
    # End performance plus continuous progress prediction target, never a gate.
    return f[-1,:,22].astype(float)+.06*f[:,:,[21,49,47,20,18]].max(0).sum(1)+.1*f[1:,:,22].mean(0)
def stats(s,r,bank):
    with np.load(root(s)/(key('stats',r-1)+'_last.npz'))as z:
        f=z['states'].astype(int);a=z['actions'].astype(int)
    y=outcome(f)
    m=legal_at(f[:-1])
    assert np.take_along_axis(m,a[...,None],-1).all()
    new=[]
    slots=3
    for role in range(slots):
        active=m[:,:,role,:].sum(-1)>1
        ix=active.ravel()
        y0=np.broadcast_to(y,active.shape)[active]
        obs=f[:-1][active]
        tick=np.arange(T).repeat(B)[ix]
        allowed=m[:,:,role,:][active].astype(float)
        act=a[:,:,role][active]
        if not len(act):continue
        raw=[('a=='+v,np.eye(len(ACT))[i]) for i,v in enumerate(ACT)]
        opts=[]
        for label,basis_v in raw:
            if allowed[:,ACT.index(label[3:])].sum()>=32:
                opts.append((label,np.broadcast_to(basis_v,allowed.shape)))
        for goal in ('t','l','f','m','u','b'):
            for axis,neg,pos in [('x','left','right'),('y','up','down')]:
                v=goal+axis
                dif=obs[:,NAMES.index(v)]
                z0=np.sign(dif)[:,None]*(np.eye(len(ACT))[ACT.index(pos)]-np.eye(len(ACT))[ACT.index(neg)])
                opts.append((f'sign({v})*((a=={pos})-(a=={neg}))',z0))
        z=np.stack([v for _,v in opts],-1)
        x=z[np.arange(len(act)),act,:]-(z*allowed[:,:,None]).sum(1)/allowed.sum(1)[:,None]
        gates=[('1',np.ones(len(x),bool))]
        for label,col in zip(NAMES+['t'],[*obs.T,tick]):
            mid=int(np.median(col))
            if mid==col.max():mid-=1
            for op,mask in [('<=',col<=mid),('>',col>mid)]:
                if mask.sum()>=96 and (~mask).sum()>=96:gates.append((label+op+str(mid),mask))
        mask=np.asarray([a0 for _,a0 in gates],float)
        mean=(mask@y0)/mask.sum(1)
        sx=mask@x
        cov=mask@(x*y0[:,None])-mean[:,None]*sx
        scores=cov/np.sqrt(32+np.maximum(0,mask@(x*x)-sx**2/mask.sum(1)[:,None]))
        existing={(v['gate'],v['features'][0]) for v in bank}
        taken=set()
        for i in np.argsort(-abs(scores.ravel())):
            j,k=divmod(i,len(opts))
            feat=opts[k][0]
            gate=f'(role=={role}) and ({gates[j][0]})'
            if abs(scores[j,k])<1e-7 or k in taken or (gate,feat)in existing:continue
            taken.add(k)
            new.append(dict(name=f's{r}_{role}_{k}',gate=gate,features=[feat],reward=f'{.18 if scores[j,k]>0 else -.18}*({feat})',
                success='n_win>win',purpose=f'logged conditional association {scores[j,k]:.4f}'))
            if len(taken)==(8 if slots==2 else 5):break
    return dict(invent=new,revise=[dict(name=v['name'],gate=v['gate'],reward='0')for v in bank if v['reward']!='0'])
from channels import *
def decision(s,arm,r,old):
    prev=old.get('bank',[])
    if arm=='ppo':return prev,blank(),empty()
    if arm=='stats':
        q=stats(s,r,prev)
        return extend(prev,q),blank(),q
    if arm=='f00' and r==3:
        return [dict(x) for x in prev], dict(old.get('tactics',blank())), dict(node='f003_keep',hash='',T=False,D=False)
    k=node(arm,r)
    p=load(root(s)/'plans'/(k+'.json'))
    t,d=bits(arm,r)
    lib,tac=apply_plan(prev,old.get('tactics',blank()),p,t,d)
    return lib,tac,dict(node=k,hash=digest(p),T=t,D=d)
