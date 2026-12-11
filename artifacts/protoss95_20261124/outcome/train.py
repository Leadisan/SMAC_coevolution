"""Offline dual supervision: natural-game returns and verified first-divergence relative outcomes."""
import hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
torch.set_num_threads(2)
def groups(seed):
    return np.array([int(hashlib.sha256(str(x).encode()).hexdigest()[:8],16)%5 for x in seed])
def main():
    a=np.load(HERE/'development.npz');b=np.load(HERE/'forks.npz')
    xa,ya,sa=[a[k] for k in ('X','Y','S')]
    l,r,y,s=[b[k] for k in ('L','R','Y','S')]
    dev=groups(sa)!=0;train_pairs=groups(s)!=0
    def fit(full,iterations):
        torch.manual_seed(38);rng=np.random.default_rng(843)
        take=np.ones(len(sa),bool) if full else dev;both=np.ones(len(s),bool) if full else train_pairs
        mean=xa[take].mean(0);sd=np.maximum(.2,xa[take].std(0))
        def ten(x):return torch.as_tensor(x,dtype=torch.float)
        def normal(x):return ten(np.clip((x-mean)/sd,-8,8))
        X=normal(xa);Y=ten(ya);L=normal(l);R=normal(r);D=ten(y)
        net=nn.Sequential(nn.Linear(X.shape[1],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,5))
        opt=torch.optim.AdamW(net.parameters(),lr=.0016,weight_decay=.003)
        ids=np.flatnonzero(take);pids=np.flatnonzero(both)
        _,inv,cnts=np.unique(sa[ids],return_inverse=True,return_counts=True);p=1/np.sqrt(cnts[inv]);p/=p.sum()
        py=.35+np.abs(y[pids]);py/=py.sum()
        history=[];best=(float('inf'),0)
        for t in range(1,iterations+1):
            j=rng.choice(ids,384,p=p);k=rng.choice(pids,96,p=py)
            z=net(X[j]);target=Y[j]
            loss=F.binary_cross_entropy_with_logits(z[:,0],target[:,0])
            lw=1.-.65*target[:,5]
            short=F.smooth_l1_loss(z[:,1:5],target[:,1:5],reduction='none')
            loss+=.8*(short*lw[:,None]).mean()
            margin=net(R[k])[:,0]-net(L[k])[:,0]
            # Later continuation also changes in whole-policy pairs; neutral comparisons regularize the ranker.
            loss+=.30*F.smooth_l1_loss(margin,2.*D[k]);opt.zero_grad();loss.backward();opt.step()
            if not full and t%40==0:
                with torch.no_grad():
                    zz=net(X[~dev]);delta=(net(R[~train_pairs])[:,0]-net(L[~train_pairs])[:,0]);truth=D[~train_pairs]
                    m=truth.abs()>.01;acc=(delta[m].sign()==truth[m].sign()).float().mean().item()
                    bce=F.binary_cross_entropy_with_logits(zz[:,0],Y[~dev,0]).item()
                    mae=(zz[:,1]-Y[~dev,1]).abs().mean().item()
                    metric=bce+.15*mae+.09*(1.-acc)
                history.append(dict(step=t,bce=bce,net_hp_mae=mae,direction_accuracy=acc,criterion=metric))
                best=min(best,(metric,t))
        if full:
            data=dict(mean=mean,sd=sd)
            for j,i in enumerate((0,2,4)):
                data['w'+str(j)]=net[i].weight.detach().numpy().T.copy();data['b'+str(j)]=net[i].bias.detach().numpy().copy()
            np.savez_compressed(HERE/'model.npz',**data)
        return best,history
    best,history=fit(False,520);fit(True,best[1])
    report={'natural_states':len(sa),'paired_forks':len(s),'dev_seed_holdout':int((~dev).sum()),'best_step':best[1],'metrics':history}
    (HERE/'fit.json').write_text(json.dumps(report,indent=1));print(history[best[1]//40-1],flush=True)
if __name__=='__main__':main()
