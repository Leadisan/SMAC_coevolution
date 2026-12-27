from programs import *
def measure(rec):
    f=rec['states'].astype(int)
    a=rec['actions']
    done=f[-1,:,22]>0
    ever=f.max(0)
    tot=np.bincount(a[:,:,0].ravel(),minlength=10)
    request=(a[:,:,0]==6)|(a[:,:,0]==7)
    held=(f[:,:,17]>0)&(f[:,:,18]>0)
    record=dict(wins=int(done.sum()),any_wood=int(ever[:,17].sum()),any_stone=int(ever[:,18].sum()),
        warriors_reached_table=int(ever[:,16].sum()),warrior_harvested=int(ever[:,21].sum()),
        supplier_harvest=[int(ever[:,i].sum())for i in [19,20]],
        deliveries=[int((a[:,:,i]==8).sum())for i in [1,2]],
        warrior_actions=tot.tolist(),
        request_switches=int((request[:-1]&request[1:]).sum()),
        ready_by_tick_nine_no_sword=int((held[:10].any(0)&~done).sum()),
        both_materials_by_tick_nine=int(held[:10].any(0).sum()),
        failure_missing_wood_stone_both_neither=[int((~done & (ever[:,17]==w)&(ever[:,18]==s)).sum()) for w,s in [(0,1),(1,0),(0,0),(1,1)]],
        sword_by_tick=f[1:,:,22].sum(1).tolist())
    return record
def examples(rec,howmany,seed):
    rng=np.random.default_rng(seed)
    f=rec['states']
    a=rec['actions']
    selected=[]
    for outcome in (1,0):
        candidates=np.flatnonzero(f[-1,:,22]==outcome)
        selected+=rng.permutation(candidates)[:howmany].tolist()
    out=[]
    for i in selected:
        frames=[]
        for t in range(T):
            if f[t,i,22]:break
            frames.append(''.join(map(str,a[t,i]))+':'+''.join(map(str,f[t+1,i,16:25])))
        out.append(dict(id=i,initial=f[0,i].tolist(),timeline=' '.join(frames)))
    return out
def evidence(s,k,details=True):
    d=root(s)
    row=load(d/(k+'.json'))
    with np.load(d/(k+'_dev.npz'))as dev:
        out=dict(stage=k[-1] if k!='base'else '0',greedy=measure(dev))
        if details:out['greedy_traces']=examples(dev,4,345)
    if details:
        with np.load(d/(k+'_last.npz'))as last:
            out['exploring']=measure(last)
            out['exploring_traces']=examples(last,2,224)
        out['option_usage']=row['dev']['usage']
        out['training_signal']=row['ledger'][-1]['usage']
        out['change_l2']=np.round(row['skill_change'],3).tolist()
    return out
def build(s,arm,r):
    d=root(s)
    lib=[]
    history=[]
    for t in range(r):
        k=key(arm,t)
        if t:
            plan=load(d/'plans'/(k+'.json'))
            lib=extend(lib,plan)
            history.append(dict(round=t,diagnosis=plan['diagnosis'],prediction=plan['prediction']))
    visible=0 if arm=='open' else r-1
    ev=[evidence(s,key(arm,t),t==visible)for t in range(visible+1)]
    return dict(round_to_design=r,latest_measured_round=visible,library=lib,previous_thinking=history,feedback=ev)
