"""Paired outcomes and episode-level temporal attribution. No sample filtering."""
from audit import *
from evidence import window,first,fields
from collections import Counter

def bootstrap(data):
    rng=np.random.default_rng(110772)
    def weights(n,b):
        w=np.zeros((20000,n))
        for h in range(b):
            w[:,h::b]=rng.multinomial(n//b,np.full(n//b,b/n),size=len(w))
        return w/n
    A=weights(len(SEEDS),3);B=weights(TEST,8)
    result=[]
    for key,x in data.items():
        alpha=.025 if key in ('F-S','F-T') else .05
        samples=((A@x)*B).sum(1)
        lo,hi=100*np.quantile(samples,[alpha/2,1-alpha/2])
        result.append(dict(name=key,diff=100*x.mean(),lo=lo,hi=hi,level=1-alpha,up=int((x>0).sum()),down=int((x<0).sum()),
                           teams_up=int((x.sum(1)>0).sum()),teams_down=int((x.sum(1)<0).sum())))
    return result

def compare(q1,q2,idx):
    def take(q):
        m=q['ep']==idx
        return [q[k][m]for k in ('act','o','av')]
    a,o,v=take(q1);b,p,w=take(q2)
    n=min(len(a),len(b));t=first((a[:n]!=b[:n]).any(1))
    end=n if t<0 else t+1
    # Count chronology only on verified exact legal prefixes
    paired=np.array_equal(o[:end],p[:end]) and np.array_equal(v[:end],w[:end])
    return t,set([] if t<0 else np.flatnonzero(a[t]!=b[t]).tolist()),int(paired)
def eligibility(s,q):
    _,lib,tac=config(s,'F')
    h=read(path(s)/'F.plan.json')['invent']
    if not h:return np.zeros(q['act'].shape,bool)
    return signals(h,*fields(q),tac)[2][0][...,1]
def measure():
    seal=read(Z/'sealed.json');stamp=sha(Z/'sealed.json')
    assert (Z/'logs/blind.exit').read_text().strip()=='0'
    held={};rows=[];episodes=[];steps=0
    for s in SEEDS:
        dest=Z/'held'/str(s);qs={};es={}
        for name in TESTS:
            x=read(dest/(name+'.json'));f=dest/(name+'.npz')
            k,lib,tac=config(s,name)
            assert x['cfg']==seal['deployment'][f'{s}/{name}']==digest([k,lib,tac]) and x['stamp']==stamp
            assert x['state']==sha(f) and sha(path(s)/(k+'.json'))==seal['stages'][f'{s}/{k}']
            assert sha(path(s)/(k+'.pt'))==read(path(s)/(k+'.json'))['ck']
            es[name]=x['episodes'];q=qs[name]=check_states(es[name],f,IDFIRST,TEST,held)
            steps+=len(q['ep'])
            for i,e in enumerate(es[name]):
                a,t=window(e,q['av'][q['ep']==i])
                episodes.append(dict(seed=s,layout=e['seed'],group=name,won=e['win'],length=len(e['trace']),front=t[0],
                        rear=t[1],kill=t[2],loss=t[3],early=a[4],intact=a[5],focus=a[8]))
        eligible={name:eligibility(s,qs[name])for name in ['noD','neither']}
        for i in range(TEST):
            p,pre,vp=compare(qs['F'],qs['noI'],i)
            t,post,vt=compare(qs['F'],qs['noD'],i)
            j,old,vo=compare(qs['noD'],qs['neither'],i)
            times={name:[first(a)for a in x[qs[name]['ep']==i].T]for name,x in eligible.items()}
            g,h=times['noD'],times['neither']
            strict=bool(0<=p<t and vp and vt and vo and j==p and old==pre and pre.isdisjoint(post))
            opened=[a for a in post if strict and p<g[a]<=t and h[a]<0]
            earlier=[a for a in post if strict and p<g[a]<=t and h[a]>t]
            outcome={name:es[name][i]['win']for name in TESTS}
            rows.append(dict(seed=s,layout=IDFIRST+i,**outcome,I_first=p,I_agents=sorted(pre),D_first=t,D_agents=sorted(post),
                       prefix=int(vp and vt and vo),G_I=g,G_off=h,reachI=int(max(g)>=0),reach0=int(max(h)>=0),
                       ordered_disjoint=int(strict),opened=opened,earlier=earlier,chain=int(bool(opened or earlier))))
        print('checked',s,time.time(),flush=True)
    assert len(set(held.values()))==TEST and not set(held.values()).intersection(seal['history']+seal['dev']+seal['train'])
    def mat(n):return np.array([r[n]for r in rows],int).reshape(len(SEEDS),TEST)
    a,b,d,c,e,m,n,z=[mat(k)for k in TESTS]
    result=bootstrap({'F-S':a-e,'F-T':a-b,'F-D':a-d,'F-C':a-c,'T-C':b-c,'D-C':d-c,'F-T-D+C':a-b-d+c,
         'addD_withI':a-n,'addD_withoutI':m-z,'switchInteraction':a-n-m+z,'changeReach':mat('reachI')-mat('reach0')})
    sums={k:int(mat(k).sum())for k in TESTS}
    tally={k:dict(Counter(str(r['F']-r['noD'])for r in rows if r[k]))for k in ('prefix','ordered_disjoint','opened','earlier','chain')}
    costs=dict(**seal['costs'],held_games=len(episodes),held_steps=steps,total_joint_steps=steps+seal['costs']['training_steps']+seal['costs']['dev_steps'])
    table('pairs.csv',rows);table('episodes.csv',episodes);table('contrasts.csv',result)
    obj=dict(seal=stamp,costs=costs,wins=sums,per_arm=len(rows),contrasts=result,chains=tally)
    save(Z/'results.json',obj);print(json.dumps(obj,indent=1))
if __name__=='__main__':measure()
