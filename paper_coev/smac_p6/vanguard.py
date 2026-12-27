from play import *
from paper_coev.protocol import digest
import csv
FIRST=3910000
def spec(k):
    rng=np.random.default_rng(k)
    far=(k%4)>=2
    stalker=k%2==0
    team=['stalker']*2+['zealot']*3
    v='stalker'if stalker else 'zealot'
    team.remove(v)
    cy=rng.uniform(11,21)
    side=rng.choice([-1,1])
    head=np.array([rng.uniform(14.2,14.8),cy])
    # Rear squad deliberately outside immediate support range.
    center_y=cy+side*rng.uniform(*( (7.8,9.1) if far else (1,2.5)))
    center_y=np.clip(center_y,3.5,28.5)
    center_x=3.1 if far else 4.1
    for _ in range(1000):
        rear=np.array([center_x,center_y])+rng.uniform([-1.6,-2.6],[1.6,2.6],(4,2))
        if np.linalg.norm(rear-head,axis=1).min()<9.5:continue
        if (np.linalg.norm(rear[:,None]-rear,axis=2)+5*np.eye(4)).min()>1.55:break
    else:raise ValueError(k)
    e=np.array([[18.4,cy-1.25],[18.4,cy+1.25],[26,cy],[27.9,cy+2.2],[27.9,cy-2.2]])+rng.uniform(-.45,.45,(5,2))
    return dict(seed=k,ally_team=[v]+rng.permutation(team).tolist(),enemy_team=['stalker','zealot']+rng.permutation(['stalker','zealot','zealot']).tolist(),
       ally_start_positions=np.vstack((head,rear)).tolist(),enemy_start_positions=e.tolist(),meta=dict(seed=k,far=bool(far),vanguard=v))
def openings(vec,ids,j):
    parts=[spec(FIRST+j+i) for i in ids]
    for i,p in zip(ids,parts):vec.parents[i].send(('eval_reset',(p,True)))
    rows=[vec.parents[i].recv()for i in ids]
    eps=[]
    for (o,state,av,meta),p in zip(rows,parts):
        assert meta['seed']==p['seed']
        assert np.array_equal(o[:,-3:].sum(0),[2,3,0]) and np.array_equal(state[40:75].reshape(5,7)[:,-3:].sum(0),[2,3,0])
        pos=o[:,87:89]*32
        i=int(pos[:,0].argmax())
        assert o[i,89+int(meta['vanguard']=='zealot')]==1 and pos[i,0]>12
        gap=float(np.linalg.norm(pos-pos[i],axis=1)[np.arange(5)!=i].min())
        # Geometry check only, state is never passed to the actor. Local visibility is measured separately.
        raw=state[:40].reshape(5,8)[:,2:4]
        scale=(raw*(pos-16)).sum(0)/(raw*raw).sum(0)
        assert np.allclose(raw*scale+16,pos,atol=.005)
        enemies=state[40:75].reshape(5,7)[:,1:3]*scale+16
        distances=np.sort(np.linalg.norm(enemies-pos[i],axis=1))
        assert gap>6 and distances[1]<7,(gap,distances,pos,enemies)
        see=int((o[i,4:49].reshape(5,9)[:,4]>0).any())
        eps.append(dict(**meta,slot=i,start_gap=gap,visible=see,enemy_distances=distances.tolist(),trace=[]))
    return np.stack([r[0]for r in rows]),np.stack([r[2]for r in rows]),eps
@torch.no_grad()
def run(vec,s,a):
    k=key(a,3)if a!='base' else 'base'
    stamp=sha(Z/'vanguard.sha256')
    out=Z/'vanguard'/str(s)/(a+'.json')
    if out.exists():assert read(out)['stamp']==stamp;return
    file=path(s)/(k+'.json')
    assert sha(file)==read(Z/'sealed.json')['stages'][f'{s}/{k}']
    row=read(file)
    assert row['ck']==sha(ck(s)if k=='base'else path(s)/(k+'.pt'))
    net,w=new(s,k,row['bank'])
    games=[]
    for j in range(0,TEST,N):
        live=list(range(N))
        o,av,eps=openings(vec,live,j)
        h=torch.zeros((1,N*5,net.hidden_dim),device=device)
        last=torch.zeros((N*5,11),device=device)
        prev=-np.ones((N,5),'f')
        for t in range(vec.episode_limit):
            b,_,_=signals(row['bank'],o,av,prev,np.full(N,t))
            x=net.build_actor_input(tensor(o).flatten(0,1),last,None)
            logits,h=actor(net,w,x[None],tensor(b).flatten(0,1)[None],tensor(av).flatten(0,1)[None],h)
            ac=logits[0].argmax(-1)
            last=F.one_hot(ac,11).float()
            prev=ac.cpu().numpy().reshape(N,5)
            results=take(vec,live,prev)
            for i,(oo,_,aa,rew,done,info)in zip(live.copy(),results):
                v=eps[i]['slot']
                pos=o[i,:,87:89]*32
                alive=av[i,:,0]==0
                ok=alive&(np.arange(5)!=v)
                dist=float(np.linalg.norm(pos-pos[v],axis=1)[ok].min()) if alive[v]and ok.any() else -1.
                target=int(prev[i,v])
                same=target>=6 and (prev[i]==target).sum()>=2
                eps[i]['trace'].append([int(alive.sum()),dist,int(same)]+prev[i].tolist())
                if done:
                    eps[i]['win']=int(info.get('battle_won',False))
                    live.remove(i)
                else:o[i],av[i]=oo,aa
            if not live:break
        assert not live
        games+=eps
        print(s,a,len(games),time.time(),flush=True)
    save(out,dict(stamp=stamp,seed=s,variant=a,games=games))
def score():
    assert (Z/'logs/vanguard.exit').read_text().strip()=='0'
    baseline=read(Z/'held'/str(SEEDS[0])/'base.json')['episodes']
    other=set(e['initial_state_hash']for e in baseline)
    rows=[];ref=None;report={}
    for a in ['base']+ARMS:
        subset=[]
        for s in SEEDS:
            q=read(Z/'vanguard'/str(s)/(a+'.json'))
            assert q['stamp']==sha(Z/'vanguard.sha256') and q['seed']==s and q['variant']==a
            games=q['games']
            assert [e['seed']for e in games]==list(range(FIRST,FIRST+TEST))
            h=[e['initial_state_hash']for e in games]
            if ref is None:ref=h
            assert ref==h and len(set(h))==TEST and not other.intersection(h)
            for e in games:
                link=fire=-1
                for i,(alive,dist,same,*ac) in enumerate(e['trace']):
                    if alive<5:break
                    if 0<=dist<=6 and link<0:link=i
                    if link>=0 and same and fire<0:fire=i
                subset.append(dict(seed=s,arm=a,layout=e['seed'],far=int(e['far']),vanguard=e['vanguard'],init=e['initial_state_hash'],
                        win=e['win'],link=link,fire=fire,start_gap=e['start_gap'],visible=e['visible'],second_enemy=e['enemy_distances'][1]))
        rows+=subset
        def count(q):
            z=[e for e in q if e['link']>=0]
            h=[e for e in z if e['fire']>=0]
            wins=lambda t:sum(e['win']for e in t)
            return dict(n=len(q),win=wins(q),link=len(z),wlink=wins(z),fire=len(h),wfire=wins(h),bypass=wins(q)-wins(h))
        report[a]=dict(total=count(subset),far=count([e for e in subset if e['far']]),near=count([e for e in subset if not e['far']]),by_seed=[count([e for e in subset if e['seed']==s])['win']for s in SEEDS])
        print(a,report[a]['total'])
    with (Z/'vanguard.csv').open('w',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    save(Z/'vanguard_scores.json',report)
if __name__=='__main__':
    if sys.argv[1]=='score':score()
    else:
        s=SEEDS[int(sys.argv[1])]
        vec=SubprocSMACVecEnv(N,base_seed=s*100)
        try:
            for a in ['base']+ARMS:run(vec,s,a)
        finally:vec.close()
