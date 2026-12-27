import os,sys
sys.path.insert(0,os.environ['F'])
from blind import *
dest=Path(os.environ['U'])/'cases'
s=31103
k,lib,tac=config(s,'BB')
net,w=new(s,k,lib,device)
net.eval()
@torch.no_grad()
def explain(j):
    name=str(IDFIRST+j);z=read(dest/(name+'.json'))
    with np.load(dest/(name+'.npz'))as data:o,av,ac=[data[k]for k in ('o','av','a')]
    source=Z/'held'/str(s)
    for label in ['BB','only_old','minusP','minusPD']:
        h=read(source/(label+'.json'))['episodes'][j]
        assert h['initial_state_hash']==z['off']['initial_state_hash']
        print(name,label,h['win'],len(h['trace']))
    ctx=torch.zeros((1,40,net.hidden_dim),device=device)
    last=torch.zeros((40,11),device=device)
    lead=o[0,:,:,87]*32>12
    out={label:[]for label in z}
    cv=lambda v:np.round(np.array(v,dtype='d'),5).tolist()
    for t in range(len(o)):
        prev=ac[t-1]if t else -np.ones((8,5),'f')
        b,_,ev,geo=signals(lib,o[t],av[t],prev,np.full(8,t),lead,tac)
        state,u=compute(o[t],av[t],prev,np.full(8,t))
        active=np.zeros((8,5),'f');active[1]=1;active[2]=t==7;active[3]=t>7;active[4]=7<=t<=10;active[5]=t>=11
        active[6,3]=1;active[7]=1;active[7,3]=0
        x=net.build_actor_input(tensor(o[t],device).reshape(-1,92),last,None)
        asT=lambda v:tensor(v,device).flatten(0,1)[None]
        applied=b.copy();applied[..., -5:-1]*=active[:,:,None,None]
        actual,_=actor(net,w,x[None],asT(applied),asT(av[t]),ctx,geo=asT(geo))
        y,ctx,c=actor(net,w,x[None],asT(b),asT(av[t]),ctx,geo=asT(geo),return_skill_logits=True)
        y=y.cpu().numpy().reshape(8,5,11);c=c.cpu().numpy().reshape(8,5,11,-1)[...,-4:]
        raw=y-c.sum(-1)
        a=actual[0].argmax(-1).cpu().numpy().reshape(8,5)
        last=F.one_hot(torch.tensor(ac[t],device=device).long().reshape(-1),11).float()
        for m,key in enumerate(z):
            if t>=len(z[key]['trace']):continue
            assert np.array_equal(ac[t,m],a[m]),(j,t,m,ac[t,m],a[m])
            for g in np.where(ev[-1][m,:,0])[0]:
                d=[state[h][m,g,0] for h in ['ex','ey','ax','ay','backup','fragile','dist','foes']]
                out[key].append(dict(t=t,unit=int(g),previous=int(prev[m,g]),geometry=cv(d),
                     act=int(a[m,g]),without=int(raw[m,g].argmax()),withD=int(y[m,g].argmax()),
                     baseEminusN=cv(raw[m,g,4]-raw[m,g,2]),termsEminusN=cv(c[m,g,4]-c[m,g,2]),
                     totalEminusN=cv(y[m,g,4]-y[m,g,2])))
    print([v for v in out['full'] if v['unit']==3 and v['t']<=10])
    print('direct changes',[(v['t'],v['unit'],v['without'],v['withD'])for v in out['full']if v['without']!=v['withD']])
    save(dest/(name+'.logits.json'),out)
for j in [11,23]:explain(j)
