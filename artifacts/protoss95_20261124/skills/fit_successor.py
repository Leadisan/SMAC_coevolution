"""Groupwise boosting for the incumbent's next legal per-actor action from public game state."""
from ctypes import CDLL,c_double,c_int,c_float,POINTER
from pathlib import Path
import gzip,json,numpy as np
from scipy.special import expit
H=Path(__file__).resolve().parent;R=H.parents[2]
lib=CDLL(str(H/'successor_export.so'));lib.joint_features.argtypes=[POINTER(c_double),POINTER(c_int),POINTER(c_int),POINTER(c_float)]
def records(root,splits):
    xx=[];yy=[];prev=[];groups=[]
    for s in splits:
        for p in sorted((root/s/'giant_cover_switch').glob('*/1/trace.jsonl.gz')):
            with gzip.open(p,'rt') as f:rows=list(map(json.loads,f))
            last=[-1]*5
            for f in rows:
                board=(c_double*70)()
                for off,units in ((0,f['allies']),(5,f['visible_enemies'])):
                    for k,u in units.items():
                        j=7*(off+int(k[1:]));board[j:j+7]=[*u[1],u[2],u[3],u[4] or 0,{73:1,74:2,4:3}[u[0]],0]
                masks=np.asarray(f['masks'],dtype='i');out=np.zeros((5,11,32),'f')
                lib.joint_features(board,masks.ctypes.data_as(POINTER(c_int)),(c_int*5)(*last),out.ctypes.data_as(POINTER(c_float)))
                if f['visible_enemies']:
                    for a in f['allies']:
                        i=int(a[1:]);allowed=np.flatnonzero(masks[i]);cmd=f['actions'][i]
                        if cmd==0 or len(allowed)<2:continue
                        assert cmd in allowed
                        xx.append(out[i,allowed].copy());yy.extend(allowed==cmd);prev.extend(allowed==last[i]);groups.append(len(allowed))
                last=f['actions']
    return np.concatenate(xx),np.asarray(yy,'f'),np.asarray(prev),np.asarray(groups)
def bins(x):
    cuts=[np.unique(np.quantile(col,np.linspace(.02,.98,18))) for col in x.T]
    return np.stack([np.searchsorted(cut,col,side='left') for cut,col in zip(cuts,x.T)],axis=1).astype('B'),cuts
def fit_tree(X,g,h,ind,depth,reg=22.):
    G=g[ind].sum();H=h[ind].sum();out=float(np.clip(G/(H+reg),-1.5,1.5))
    if depth==0 or len(ind)<140:return out
    best=None;gain=2.
    for j in range(X.shape[1]):
        values=X[ind,j];grad=np.cumsum(np.bincount(values,weights=g[ind],minlength=20));hes=np.cumsum(np.bincount(values,weights=h[ind],minlength=20))
        split=grad**2/(hes+reg)+(G-grad)**2/(H-hes+reg)-G**2/(H+reg)
        split[(hes<6)|(H-hes<6)]=-1.;k=np.argmax(split)
        if split[k]>gain:gain=split[k];best=j,int(k)
    if best is None:return out
    j,k=best;m=X[ind,j]<=k
    return [j,k,fit_tree(X,g,h,ind[m],depth-1),fit_tree(X,g,h,ind[~m],depth-1)]
def apply(tree,x,out,ix):
    if not isinstance(tree,list):out[ix]+=.28*tree;return
    j,k,a,b=tree;yes=x[ix,j]<=k;apply(a,x,out,ix[yes]);apply(b,x,out,ix[~yes])
def emit(node,cuts):
    if not isinstance(node,list):return f'{node:.7f}'
    j,k,a,b=node
    return f'(f[{j}]<={cuts[j][k]:.9f}?{emit(a,cuts)}:{emit(b,cuts)})'
def main():
    x,y,last,ns=records(R/'artifacts/cycle_20261122/protoss/games',('learn','dev'));te,ty,tl,tn=records(H.parent/'trials/games',('train1','train2','train3'))
    X,cut=bins(x);T=np.stack([np.searchsorted(c,v,side='left') for c,v in zip(cut,te.T)],axis=1).astype('B')
    starts=np.r_[0,np.cumsum(ns)[:-1]];ts=np.r_[0,np.cumsum(tn)[:-1]];ix=np.arange(len(y));it=np.arange(len(ty));rng=np.random.default_rng(36)
    score=np.zeros(len(y));v=np.zeros(len(ty));forest=[];metrics=[]
    for i in range(50):
        exp=np.exp(score-np.repeat(np.maximum.reduceat(score,starts),ns));pr=exp/np.repeat(np.add.reduceat(exp,starts),ns)
        # Subsample whole actor choice sets without breaking the groupwise normalizer.
        subset=ix[np.repeat(rng.random(len(ns))<.64,ns)];tree=fit_tree(X,y-pr,np.maximum(.015,pr*(1-pr)),subset,4)
        apply(tree,X,score,ix);apply(tree,T,v,it);forest.append(tree)
        if i%10==9:
            picks=(np.maximum.reduceat(v,ts) == np.add.reduceat(v*ty,ts))
            hit=[]
            for j,n in zip(ts,tn):hit.append(ty[j+int(np.argmax(v[j:j+n]))])
            metrics.append({'iterations':i+1,'accuracy':float(np.mean(hit))})
    output={'training_actor_decisions':len(ns),'held_actor_decisions':len(tn),'holding_previous_action_accuracy':float(np.mean(np.add.reduceat(ty*tl,ts))),'held_scores':metrics}
    (H/'successor_fit.json').write_text(json.dumps(output,indent=2));(H/'successor_model.inc').write_text('double successor_score(const double*f){ return .28*('+ '+'.join(emit(t,cut) for t in forest)+');}\n')
    print(output,flush=True)
if __name__=='__main__':main()
