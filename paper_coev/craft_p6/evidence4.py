from programs import *
def progress(f):
    return np.stack([f[:,:,46]|f[:,:,47], f[:,:,47], f[:,:,20]|f[:,:,18]|f[:,:,22], f[:,:,18]|f[:,:,22], f[:,:,22]],-1)
def measure(rec):
    f=rec['states'].astype(int)
    a=rec['actions']
    done=f[-1,:,22]>0
    ever=f.max(0)
    reached=progress(f).max(0)
    def group(event):
        return [int(event.sum()),int(done[event].sum())]
    return dict(wins=int(done.sum()),stages_by_tick=progress(f)[1:].sum(1).T.tolist(),
        last_stage_counts=np.bincount(reached.sum(1),minlength=6).tolist(),
        actions_per_role=[np.bincount(act.ravel(),minlength=len(ACT)).tolist()for act in a.transpose(2,0,1)],
        episode_and_win_counts=dict(W_gives=group((a[:,:,0]==10).any(0)),F_gives_M=group((a[:,:,1]==10).any(0)),
          F_gives_W=group((a[:,:,1]==8).any(0)),overlap=group((f[:,:,56]>1).any(0)),
          W_harvest=group(ever[:,21]>0),F_harvest=group(ever[:,49]>0),near_forge=group(ever[:,16]>0),
          iron_received_but_no_wood=group(((f[:,:,18]>0)&(f[:,:,17]==0)&(f[:,:,22]==0)).any(0)),
          at_both_with_materials_before_deadline=group((f[:-1,:,16]&f[:-1,:,17]&f[:-1,:,18]).any(0))))
def examples(rec,howmany,seed):
    rng=np.random.default_rng(seed)
    f,a=rec['states'],rec['actions']
    stages=progress(f).max(0).sum(1)
    chosen=[]
    for i in range(6):
        bucket=np.flatnonzero(stages==i)
        chosen+=rng.permutation(bucket)[:howmany if i in [4,5] else 1].tolist()
    out=[]
    for i in chosen:
        frames=[]
        for t in range(T):
            if f[t,i,22]:break
            frames.append(''.join('0123456789AB'[v]for v in a[t,i])+':'+''.join(map(str,f[t+1,i,[16,17,18,19,20,21,22,23,24,45,46,47,48,49,55,56]])))
        out.append(dict(id=i,initial=f[0,i].tolist(),timeline=' '.join(frames)))
    return out
def evidence(s,k,details=True):
    d=root(s)
    row=load(d/(k+'.json'))
    with np.load(d/(k+'_dev.npz'))as dev:
        out=dict(stage=k[-1] if k!='base'else '0',greedy=measure(dev))
        if details:out['greedy_traces']=examples(dev,3,345)
    if details:
        with np.load(d/(k+'_last.npz'))as last:
            out['exploring']=measure(last)
            out['exploring_traces']=examples(last,2,224)
        out['option_usage']=row['dev']['usage']
        out['training_signal']=row['ledger'][-1]['usage']
        out['change_l2']=np.round(row['skill_change'],3).tolist()
    return out
def visible(arm,r):
    if r==1:return 0
    if arm=='foreign':return r-1
    return 2 if r==3 and arm[2]=='1' else int(arm[1])
def source(s,arm,t):
    if t and arm=='foreign':return donor(s),key('f11',t)
    return s,key(arm,t)
def packet(s,k):
    data=evidence(s,k,True)
    for field in ('option_usage','training_signal'):
        x=data.pop(field)
        data[field+'_sum']=np.round(np.sum(x,axis=0),2).tolist() if x else [0]*5
    x=data.pop('change_l2')
    data['overall_update_l2']=float(np.round(np.linalg.norm(x),3))
    return data
def build(s,arm,r):
    lib=[]; prior=[]
    for t in range(1,r):
        a=load(root(s)/'plans'/(key(arm,t)+'.json'))
        prior.append(dict(round=t,diagnosis=a['diagnosis'],prediction=a['prediction']))
        lib=extend(lib,a)
    level=visible(arm,r)
    history=[evidence(*source(s,arm,t),False)for t in range(level)]
    history.append(packet(*source(s,arm,level)))
    return dict(round_to_design=r,latest_measured_round=level,library=lib,previous_thinking=prior,feedback=history)
