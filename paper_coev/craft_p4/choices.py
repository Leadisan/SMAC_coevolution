from programs import *
def stat_plan(bank,rec,r,rewarded):
    # Per player mine a state predicate and action with high empirical association
    # with wins plus partial progress to prevent zero-win collapse.
    a=rec['actions']
    f=rec['states']
    won=f[-1,:,22].astype(float)+0.1*f[:,:,[46,47,20,18]].max(0).sum(-1)
    known={(row['gate'],row['features'][0])for row in bank}
    add=[]
    for role in range(3):
        act=a[:,:,role].ravel()
        y=np.tile(won,T)
        valid=f[:-1,:,22].ravel()==0
        if role==1:valid&=(f[:-1,:,53].ravel()==1)&((f[:-1,:,49].ravel()==0)|(f[:-1,:,19].ravel()==1))
        if role==2:valid&=f[:-1,:,18].ravel()==0
        best=0.0
        z=None
        for name in NAMES+['t']:
            vals=(np.arange(T).repeat(B) if name=='t' else f[:-1,:,NAMES.index(name)].ravel())
            for op in ['<=','>']:
                mid=int(np.floor(np.median(vals[valid]))) if valid.any() else 0
                if mid==vals[valid].max(initial=-128):mid-=1
                use=(vals<=mid if op=='<=' else vals>mid)&valid
                if use.sum()<96:continue
                gate=f'(role=={role}) and ({name}{op}{mid})'
                cnt=np.bincount(act[use],minlength=len(ACT))
                wins=np.bincount(act[use],weights=y[use],minlength=len(ACT))
                mean=y[use].mean()
                for c0 in range(len(ACT)):
                    if cnt[c0]<32 or use.sum()-cnt[c0]<32:continue
                    feature=f'a=={ACT[c0]}'
                    score=(wins[c0]-mean*cnt[c0])/np.sqrt(cnt[c0]+32.)
                    if (gate,feature) in known or score<=best:continue
                    best=score
                    z=dict(name=f'stat{role}_r{r}',gate=gate,features=[feature],reward=f'0.2*({feature})' if rewarded else '0',
                        success='n_win>win',purpose=f'co-occurrence score {score:.3f}')
        if z:add.append(z)
    return dict(invent=add,revise=[dict(name=v['name'],gate=v['gate'],reward='0') for v in bank if v['reward']!='0'])
def decision(s,arm,r,bank):
    if not r or arm=='ppo':return empty()
    if arm in ['stats','stats0']:
        with np.load(root(s)/(key(arm,r-1)+'_last.npz'))as z:return stat_plan(bank,z,r,arm=='stats')
    if arm in ('yoked','matched'):s,arm=sibling(s,arm),'full'
    return load(root(s)/'plans'/(key(arm,r)+'.json'))
