"""Training lineage, native events, team ability and input/output audits."""
from programs import *
from panels4 import schedule
from evidence4 import build
from choices import decision
import sys
def check_record(path,n,layout=None):
    with np.load(path) as z:
        f=z['states'].astype(np.int16)
        a=z['actions'].astype(np.int16)
    assert f.shape==(T+1,n,len(NAMES)) and a.shape==(T,n,3)
    assert a.min()>=0 and a.max()<len(ACT)
    if layout is not None:
        assert np.array_equal(f[0,:,:8],layout[:,[0,3,1,2],:2].reshape(n,8))
        assert np.array_equal(f[0,:,40:42],layout[:,4,:2])
        assert np.array_equal(f[0,:,25:28],layout[:,:3,2])
        assert np.array_equal(f[0,:,50] * 2+f[0,:,51]+4*f[0,:,52],layout[:,5,0])
    assert (f[0,:,[18,19,20,21,22,23,24,46,47,48,49,56]]==0).all()
    assert (f[0,:,55]==f[0,:,52]).all()
    assert (f[:,:,17]==(f[:,:,55]>0)).all() and (f[:,:,46]==(f[:,:,56]>0)).all()
    assert (a[f[:-1,:,22]>0]==0).all()
    assert (a[:4,f[0,:,50]>0,1]==0).all()
    assert not (np.isin(a[:,:,2],[1,2,3,4])&(f[:-1,:,54]==0)).any()
    for role,possible in enumerate([[0,1,2,3,4,5,6,7,9,10],[0,1,2,3,4,5,8,10],[0,1,2,3,4,5,6,8,11]]):
        assert np.isin(a[:,:,role],possible).all()
        assert (f[:-1,:,13+role][a[:,:,role]==5]==1).all()
    w,h,m=a.transpose(2,0,1)
    def change(i,v):assert np.array_equal(np.diff(f[:,:,i],axis=0),v),(path,i)
    def pre(cond,*fields):
        for i in fields:assert (f[:-1,:,i][cond]==1).all(),(path,i)
    change(22,w==9)
    pre(w==9,16,17,18)
    change(47,m==11)
    pre(m==11,45,46)
    change(20,(m==5).astype(int)-(m==8))
    pre(m==5,47)
    pre(m==8,20,24)
    change(18,(m==8).astype(int)-(w==9))
    change(21,w==5)
    change(49,h==5)
    change(19,(h==5).astype(int)-np.isin(h,[8,10]))
    change(56,(a==10).sum(2)-(m==11))
    change(55,(w==5).astype(int)+(h==8)-(w==10)-(w==9))
    pre(h==8,19,23)
    pre(h==10,19,48)
    pre(w==10,17,48)
    return f,a
