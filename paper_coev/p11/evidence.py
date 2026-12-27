from features import *

def first(x):
    y=np.flatnonzero(x)
    return int(y[0]) if len(y) else -1

def window(e,av):
    t=np.asarray(e['trace'])
    front=np.isin(np.arange(5),e['front'])
    second=first(av[:,:,6:][:,:,~front].any((1,2)))
    opener=first(av[:,:,6:][:,:,front].any((1,2)))
    kill=first(t[:,19]>0)
    loss=first(t[:,0]<5)
    reach=second>=0
    before=reach and 0<=kill<second
    return [int(x) for x in [1,e['win'],opener>=0 and (not reach or opener<second),reach,before,
           reach and t[second,0]==5,reach and t[second,0]==5 and e['win'],reach and t[second,0]<=3,
           reach and (t[second:second+6,4]>=3).any(),reach and t[second,14],kill>=0 and t[kill,0]==5]], [opener,second,kill,loss]

def local(d,label):
    a=read(d/(label+'.dev.json'));file=d/(label+'.local.npz')
    assert sha(file)==a['local_sha']
    with np.load(file) as f:q={k:f[k] for k in f}
    return a,q

def evidence(d,p):
    a,q=local(d,p+'full');z,r=local(d,p+'off')
    def rows(src,rec):
        return [window(e,rec['av'][rec['ep']==j])for j,e in enumerate(src['episodes'])]
    u,v=rows(a,q),rows(z,r)
    def sums(y):return np.array([x[0] for x in y])
    X,Y=sums(u),sums(v)
    tab={}
    for k in range(8):
        ix=np.arange(32)%8==k
        tab[('Z' if k%2 else 'S')+('far' if k%4>=2 else 'near')+('same' if k>=4 else 'opp')]=X[ix].sum(0).tolist()
    flips={k:[sum(c[i] for c in v.values())for i in ('steps','flips')]for k,v in a['profiles'].items()}
    examples=[]
    # Sample matched wins/losses, prioritizing reversals. No hand-selected layouts.
    for pair in [(1,0),(0,1),(0,0),(1,1)]:
        ids=[i for i in range(32) if (X[i,1],Y[i,1])==pair]
        for i in ids[:1]:
            e=a['episodes'][i];idx=q['ep']==i;idx0=r['ep']==i
            act,other=q['act'][idx],r['act'][idx0]
            n=min(len(act),len(other));div=first((act[:n]!=other[:n]).any(-1))
            tr=e['trace'];ex=[]
            if div>=0:
                j=int(np.flatnonzero(act[div]!=other[div])[0])
                state,_=compute(q['o'][idx][div:div+1],q['av'][idx][div:div+1],q['prev'][idx][div:div+1],np.array([div]))
                ex=[div,j,int(act[div,j]),int(other[div,j])]+[round(float(state[k][0,j,0]),2)for k in ['stalker','friends','foes','shoot','hp','shield','ex','ey','ax','ay']]
            ticks=set([0,*u[i][1],div,len(tr)-1])
            traj=[[h]+[tr[h][j]for j in (0,2,7,8,9,10,11,19)]for h in sorted(ticks)if h>=0]
            examples.append([i,*map(int,pair),e['slot'],e['front'],u[i][1],v[i][1],ex,traj])
    return dict(totals=X.sum(0).tolist(),disabled=Y.sum(0).tolist(),pairedSavedLost=[int(((X-Y)[:,1]==c).sum())for c in (1,-1)],byLayout=tab,skillUse=flips,examples=examples)

def fields(q):
    return [q[k]for k in ['o','av','prev','t','lead']]

def center(v,av):
    m=av[...,None].astype('f')
    return ((v-(v*m).sum(2,keepdims=True)/np.maximum(1,m.sum(2,keepdims=True)))*m).reshape(-1,v.shape[-1]).astype('d')
