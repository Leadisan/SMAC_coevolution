"""Features shared by native replay supervision and on-policy damage/shot forecasting."""
import numpy as np
from pathlib import Path
HERE=Path(__file__).resolve().parent
KINDS={105:1,107:2,9:3}
def frame(ally,foe):
    a=np.zeros((10,6),np.float32)
    for off,units in [(0,ally),(5,foe)]:
        for k,v in units.items():
            if isinstance(v,dict):
                if not v.get('alive',True):continue
                typ,p,h,cd=v['unit_type_id'],v['position'],v['health'],v.get('weapon_cooldown_loops')
            else:typ,p,h,cd=v
            a[off+int(k[1:])]=[KINDS[typ],*p,h,(cd or 0.) if off==0 else 0.,1.]
    return a
def encode(cur,prev,actions):
    B,N,_=cur.shape
    present=cur[:,:,5];kind=cur[:,:,0];pos=cur[:,:,1:3];hp=cur[:,:,3];cd=cur[:,:,4]
    own=np.broadcast_to(np.arange(N)[None,:]<5,(B,N));prev_ok=np.minimum(present,prev[:,:,5]);velocity=(pos-prev[:,:,1:3])*prev_ok[:,:,None]
    lost=(prev[:,:,3]-hp)*prev_ok/25.
    # Opponent commands are completely masked. Its movement is observable.
    act=np.concatenate([actions,np.full((B,5),-1,dtype=actions.dtype)],axis=1)
    toward=np.stack([(act==4)-(act==5).astype(np.int8),(act==2)-(act==3).astype(np.int8)],axis=-1)
    x=[own.astype(float),*(kind==k for k in (1,2,3)),hp/90.,cd/16.,velocity[:,:,0],velocity[:,:,1],lost,
       pos[:,:,0]/32.,pos[:,:,1]/32.,act==1,act>=6,toward[:,:,0],toward[:,:,1]]
    dp=pos[:,None,:,:]-pos[:,:,None,:];distance=np.linalg.norm(dp,axis=-1)
    angles=dp/(distance[:,:,:,None]+.01)
    target=(act[:,:,None]==(np.arange(N)[None,None,:]+1))&(np.arange(N)[None,None,:]>=5)&own[:,:,None]
    # Each unit sees the four nearby actors on its side and five opponents. We order
    # neighbors by distance, so unit numbering cannot become a seed identifier.
    ids=np.arange(N);same=(ids[:,None]<5)==(ids[None,:]<5);self_mask=np.eye(10,dtype=bool)
    for ally,k in [(True,3),(False,4)]:
        valid=present[:,None,:].astype(bool)&((same if ally else ~same)&~self_mask)[None,:,:]
        ii=np.argsort(np.where(valid,distance,1000),axis=2)[:,:,:k]
        b=np.arange(B)[:,None,None];i=ids[None,:,None]
        ok=valid[b,i,ii];dr=distance[b,i,ii];dirs=angles[b,i,ii]
        ntype=kind[b,ii];v=velocity[b,ii];mv=toward[b,ii];na=act[b,ii]
        pieces=[np.minimum(dr,15)/10,*[ntype==j for j in (1,2,3)],hp[b,ii]/90.,cd[b,ii]/16.,
                dirs[:,:,:,0],dirs[:,:,:,1],np.sum(v*dirs,axis=3),np.sum(mv*dirs,axis=3),
                target[b,i,ii],target[b,ii,i],na==1,na>=6]
        for part in pieces:
            for t in range(k):x.append(part[:,:,t]*ok[:,:,t])
    res=np.stack(x,axis=-1).astype('float32');res*=present[:,:,None]
    return res
