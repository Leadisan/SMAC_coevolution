from programs import *
def stat_plan(bank,rec,r,rewarded):
    # Per player mine a state predicate and action with high empirical association
    # with success, discounted for low support. No LLM or knowledge of the task graph.
    a=rec['actions']
    f=rec['states']
    won=f[-1,:,22].astype(float)
    known={(row['gate'],row['features'][0])for row in bank}
    add=[]
    for role in range(3):
        act=a[:,:,role].ravel()
        y=np.tile(won,T)
        valid=f[:-1,:,22].ravel()==0
        if role:valid&=f[:-1,:,16+role].ravel()==0
        best=-np.inf
        z=None
        for name in NAMES+['t']:
            vals=(np.arange(T).repeat(B) if name=='t' else f[:-1,:,NAMES.index(name)].ravel())
            for op in ['<=','>']:
                mid=int(np.floor(np.median(vals[valid]))) if valid.any() else 0
                if mid==vals[valid].max(initial=-128):mid-=1
                use=(vals<=mid if op=='<=' else vals>mid)&valid
                if use.sum()<96:continue
                gate=f'(role=={role}) and ({name}{op}{mid})'
                cnt=np.bincount(act[use],minlength=10)
                wins=np.bincount(act[use],weights=y[use],minlength=10)
                mean=y[use].mean()
                for c0 in range(10):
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
    if arm=='yoked':s,arm=sibling(s),'full'
    return load(root(s)/'plans'/(key(arm,r)+'.json'))
