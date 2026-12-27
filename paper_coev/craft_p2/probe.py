"""Independent development-only siblings. No access from upper2 or to any test scores."""
from controls import *
import sys,shutil
from collections import Counter
def options():
    menu={'uniform':dict(routes=BASE,blend=0,demands=[])}
    for g in ['acquire','handoff']:
        for skill in SK:
            if g=='handoff' and skill=='local':continue  # same event
            menu[skill+'_'+g]=dict(routes=BASE,blend=0,demands=[dict(skill=skill,goal=g,extra=100,where='all',weight=100,due=8)])
    for p in ['s10','w10','l10','r4']:
        menu['practice_'+p]=dict(routes=[p]*8,blend=75,demands=[])
    return menu
def dest(s):return OUT/'probe'/str(s)
def run(g):
    import train2 as t
    assert t.jax.default_backend()=='gpu'
    st=t.template()
    dev=np.load(OUT/'dev.npy')
    t.root=dest
    t.compose=lambda s,a,r:'base' if r==0 else ('ppo2' if r==2 else a+str(r))
    t.decision=lambda s,a,r:options()[a]
    for s in SEEDS[g::4]:
        d=dest(s)
        d.mkdir(exist_ok=True,parents=True)
        for key in ['base','ppo2']:
            for ext in ['.json','.npz']:shutil.copy2(root(s)/(key+ext),d/(key+ext))
        for r in [1,3]:
            for a in options():t.train(st,s,a,r,dev)
    print('complete',flush=True)
def report():
    ctx=contexts(np.load(OUT/'dev.npy'))
    menu=list(options())
    summary={}
    for r in [1,3]:
        values=[]
        for s in SEEDS:
            d=dest(s)
            with np.load(root(s)/('ppo%d_dev.npz'%r)) as f:
                baseline=f['times']
            row=[]
            for a in menu:
                j=load(d/(a+str(r)+'.json'))
                assert j['origin']==load(root(s)/('base.json' if r==1 else 'ppo2.json'))['sha']
                with np.load(d/(a+str(r)+'_dev.npz'))as f:
                    e=f['times']
                if a=='uniform':assert np.array_equal(e,baseline)
                y=e[:,:,8]<=T
                idx=np.array([y[:,np.where(ctx[:512]==i)[0]].sum(1).argmax() for i in range(8)])[ctx]
                match=y[idx,np.arange(B)]
                row.append(match.reshape(2,512).sum(1))
            values.append(row)
        x=np.array(values)
        delta=x-x[:,0:1]
        pick=x[:,:,0].argmax(1)
        choose=delta[np.arange(len(x)),pick,1]
        pp=lambda v:round(float(v.mean()*100/512),4)
        summary[str(r)]={'picked':dict(Counter(menu[i] for i in pick)),
               'selection_pp':pp(delta[:,:,0].max(1)),'validation_pp':pp(choose),
               'positive':int((choose>0).sum()),'negative':int((choose<0).sum()),
               'oracle_pp':pp(delta[:,:,1].max(1)),
               'mean_effect_pp':{a:pp(delta[:,i,1])for i,a in enumerate(menu)},
               'per_team_validation':delta[:,:,1].tolist(),'menu':menu}
    save_json(OUT/'probe'/'dev_only.json',summary)
    print({r:{k:v for k,v in s.items() if k!='per_team_validation'}for r,s in summary.items()})
if __name__=='__main__':
    if sys.argv[1]=='report':report()
    else:run(int(sys.argv[1]))
