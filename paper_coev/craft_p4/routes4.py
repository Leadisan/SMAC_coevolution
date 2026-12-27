"""Optimistic deadline certificate. A negative proves impossibility of the F-to-M route.
A positive is only an upper bound, never used to filter games, train, or coach."""
from common4 import *
def earliest(x,source):
    # Ignore obstacles, requests other than opening, facing and conflicts.
    code=x[:,5,0]
    d=np.abs(x[:,:4,:2]).sum(-1)
    if source=='F':
        supply=d[:,1]+1+4*((code&2)!=0)
    else:
        # Earliest handoff from warrior's own wood (any relay is slower than direct F).
        supply=np.where(code>=4,2,d[:,3]+1)
    # One tick upgrading. Bench is diagonally opposite ore from origin. No adjacent
    # square is closer than the origin along either axis. Only cardinal moves count.
    t=supply+1
    for i in range(6):
        more=d[:,2]-1>i
        t=t+(more&((code&1)!=0)&(t%3==2))+more
    return t+3 # harvest, transfer, forge
def groups(x):
    w=earliest(x,'W')<=T
    f=earliest(x,'F')<=T
    return {'F_too_late':~f&w,'neither_in_time':~f&~w,'F_not_excluded':f}
def audit(panel,s,layout,arm,f,a):
    success=f[-1,:,22]==1
    w=(a[:,:,0]==10).any(0)
    h=(a[:,:,1]==10).any(0)
    for k,v in groups(layout).items():
        if k=='neither_in_time':assert not success[v].any()
        if k=='F_too_late':assert (w[v&success]&~h[v&success]).all()
        yield dict(panel=panel,seed=s,profile=profile(s),method=arm,group=k,n=int(v.sum()),wins=int(success[v].sum()),
           W_gave=int(w[v].sum()),F_gave=int(h[v].sum()),W_gave_win=int(w[v&success].sum()),F_gave_win=int(h[v&success].sum()))
if __name__=='__main__':
    dev=np.load(W/'dev.npy')
    for code in range(8):
        print(code,{k:int(v.sum())for k,v in groups(equip(dev,code)).items()})
