"""P5 statistical miner and held-out-episode cross-prediction scoring. No environment trials."""
from programs import *
DIAG=['dG','dX','dS','dY','dP']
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
    slots=2 if r==1 else 3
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
def score(s,bank):
    if not bank:return 0.
    with np.load(root(s)/'base_last.npz')as z:
        f=z['states'].astype(int);a=z['actions'].astype(int)
    m=legal_at(f[:-1]).astype(float)
    start=vars_at(f[0],'i_')
    stream=[]
    for t in range(T):
        d=settings(f[t],t,start,a[t-1] if t else np.zeros_like(a[0]))
        bs,g=basis(bank,d,B)
        raw=bs[:,:,:,:dim(bank)]
        avg=(raw*m[t,...,None]).sum(2)/m[t].sum(2)[...,None]
        hit=raw[np.arange(B)[:,None],np.arange(3),a[t]]-avg
        bonus=credit(bank,d,g,a[t],f[t+1])[0]
        stream.append(np.concatenate([hit,bonus[...,None]],2)[:,:2])
    # Early and late feature and reward sums. Cross-fit by complete episodes.
    v=np.asarray(stream).reshape(2,T//2,B,2,-1).sum(1).transpose(1,0,2,3).reshape(B,-1)
    y=outcome(f)
    vals=[]
    for j0 in range(4):
        i=np.arange(B)%4==j0
        x=(v-v[~i].mean(0))/(v[~i].std(0)+.25)
        a0=x[~i]
        y0=y-y[~i].mean()
        coef=np.linalg.solve(a0.T@a0+128*np.eye(x.shape[1]),a0.T@y0[~i])
        vals.extend(y0[i]**2-(y0[i]-x[i]@coef)**2)
    return float(np.mean(vals))
def decision(s,arm,r,bank):
    if arm in ['ppo','dP']:return empty()
    if arm=='stats' and r>1:return stats(s,r,bank)
    if arm in ('dX','dY'):s=other(s)
    if arm in ('dS','dY','stats'):return load(root(s)/'plans/stats1.json')
    if arm in ('dG','dX'):arm='open'
    if arm in ('cross','matched'):s,arm=sibling(s,arm),'full'
    return load(root(s)/'plans'/(key(arm,r)+'.json'))
def candidates(s):
    names=['dG','dX','dS','dY','dP']
    np.random.default_rng(s*137).shuffle(names)
    return {chr(65+i):k for i,k in enumerate(names)}
def initial_stats(s):
    p=root(s)/'plans/stats1.json'
    a=stats(s,1,[])
    validate(extend([],a))
    if p.exists():assert a==load(p)
    else:save_json(p,a)
if __name__=='__main__':
    for s in SEEDS:initial_stats(s)
