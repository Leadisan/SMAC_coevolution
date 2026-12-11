"""Permutation-invariant scores of proposed joint orders using only observable StarCraft units."""
from math import dist
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
TYPES=[105,107,9];R={105:1.05,107:6.,9:1.1};DMG={105:5,107:12,9:35};S={105:1.48,107:1.125,9:1.25};HP={105:35,107:90,9:30};MV={2:(0,1),3:(0,-1),4:(1,0),5:(-1,0)}
def state_actions(t,al,en,acts):
    if not al or not en:return None
    a0=list(al);e0=list(en);p=np.array([al[a][1] for a in a0]);q=np.array([en[e][1] for e in e0]);ty=np.array([al[a][0] for a in a0]);op=np.array([en[e][0] for e in e0]);hp=np.array([al[a][2] for a in a0]);he=np.array([en[e][2] for e in e0]);cd=np.array([al[a][3] for a in a0]);rg=np.array([R[k] for k in ty]);re=np.array([R[k] for k in op]);sp=np.array([S[k] for k in ty]);damage=np.array([DMG[k] for k in ty]);edam=np.array([DMG[k] for k in op]);now=np.linalg.norm(p[:,None,:]-q[None,:,:],axis=-1);friends=np.linalg.norm(p[:,None,:]-p[None,:,:],axis=-1)
    ids=[int(x[1:]) for x in a0];eids=[int(e[1:]) for e in e0];acts=np.asarray(acts)[:,ids];B,N=acts.shape;E=len(e0);aa=np.arange(N)[None,:];bb=np.arange(B)[:,None]
    dx=(acts==4).astype(float)-(acts==5);dy=(acts==2).astype(float)-(acts==3);move=(acts>=2)&(acts<6);shot=acts>=6
    nxt=p[None,:,:]+np.stack((dx,dy),-1)*sp[None,:,None];nextd=np.linalg.norm(nxt[:,:,None,:]-q[None,None,:,:],axis=-1);nearest=np.argmin(nextd,axis=-1);tg=np.where(shot[:,:,None] & (acts[:,:,None]-6==eids),1.,0.).argmax(-1);tg=np.where(shot,tg,nearest)
    x=nextd[bb,aa,tg];d=now[aa,tg];ready=np.minimum(1,np.maximum(0,(14-cd)/9));nn=re[None,:]-now;nn2=re[None,None,:]-nextd;de=(edam*(np.clip(nn2+1,0,1)-np.clip(nn[None,:,:]+1,0,1))).sum(-1)
    own=np.mean(p,axis=0);fr=np.std(nxt,axis=1).sum(1);near_dist=np.linalg.norm(nxt-own,axis=-1);helper=(now<rg[:,None]+1.4).sum(0)[tg];threat=(now<re[None,:]+1).sum(-1);support=np.clip(1-(x-rg)/2,0,1)*damage*ready
    predicted=np.zeros((B,E));intent=np.zeros((B,E));proximity=np.zeros((B,E))
    for e in range(E):
        predicted[:,e]=((tg==e)*support*np.where(shot,1.,np.where(move,.2,.8))).sum(axis=1);intent[:,e]=((tg==e)*shot).sum(axis=1);proximity[:,e]=np.sum(nextd[:,:,e] < rg[None,:]+1.4,axis=1)
    group=[]
    for k in TYPES:
        mask=ty==k;ek=op==k
        def agg(v):
            return np.mean(v[:,mask],axis=1) if np.any(mask) else np.zeros(B)
        masksize=mask.sum()
        def broad(v):return np.broadcast_to(v,(B,N))
        carriers=(k==ty)[None,:]
        group.extend([np.full(B,masksize),np.full(B,ek.sum()),agg(broad(hp)),agg(broad(cd)),agg(broad(threat)),agg(shot),agg(move),agg(acts==1),agg(x),agg(d-x),agg(de),agg(near_dist),agg(broad(hp)*de),agg(helper),agg((x<rg+.3)*ready),agg(support),agg(he[tg]),agg(op[tg]==9),agg(op[tg]==107)])
        def eagg(f):return np.sum(f[:,ek],axis=1)
        group.extend([eagg(np.minimum(he[None,:],predicted)),eagg(predicted>=he),eagg(np.maximum(0,predicted-he)),eagg(intent),eagg(proximity)])
    group.extend([fr,np.std(nxt[:,:,0],axis=1),np.max(intent,axis=1),np.max(predicted,axis=1),np.sum(np.abs(np.diff(nxt.mean(1)-q.mean(0),axis=1)),axis=1),np.full(B,min(60,t)),np.full(B,np.max(friends)),np.full(B,min(map(min,now)))])
    return np.stack(group,axis=1).astype('float32')
class Network:
    def __init__(self,seed):self.p=np.load(D/f'joint_value_{seed}.npz')
    def __call__(self,x):
        p=self.p;x=np.clip((x-p['mu'])/p['sd'],-6,6)
        for i in range(2):x=np.maximum(0,x@p[f'w{i}']+p[f'b{i}'])
        return (x@p['w2']+p['b2']).ravel()
class Critic:
    needs_base=False
    def __init__(self,name):
        from forecast import Policy
        self.form=name.split('_')[1];seed=name.split('_')[2];self.net=Network(seed);self.base=Policy('forecast');self.t=0
    def act(self,s,unused):
        from hands import thin,choices
        base,log=self.base.act(s,None);self.t+=1;al={a:thin(u) for a,u in s['allies'].items() if u['alive']};en={e:thin(v) for e,v in s['visible_enemies'].items()}
        if not en:return base,log
        opts=choices(s,base,self.t)
        if self.form=='micro':opts=[(tag,act) for tag,act in opts if tag in ('pair_kill','cover_exit','single_focus','two_fire','cooldown_move','hydra_acquire','ling_native')]
        if self.form=='pair' and len(al)>3:return base,log
        if not opts:return base,log
        acts=[base]+[p[1] for p in opts];f=state_actions(self.t-1,al,en,acts);v=self.net(f);penalty=.17 if self.form=='cautious' else .07
        v-=np.array([.025*sum(i!=j for i,j in zip(base,a)) for a in acts]);k=int(np.argmax(v))
        if not k or v[k]-v[0]<penalty:return base,log
        return acts[k],dict(native_value=round(float(v[k]-v[0]),3),option=opts[k-1][0],previous=log)
