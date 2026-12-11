from pathlib import Path
import json,hashlib,gzip
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from clock_head import History,eligible
from tracker import Decoder
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
def collect(theta=None):
    if theta is None:theta=json.loads((HERE/'weights.json').read_text())['weights']
    X=[];Y=[];S=[];B=[];G=[]
    for p in sorted((HERE/'labels').glob('*.json.gz')):
        with gzip.open(p,'rt') as fd:ep=json.load(fd)
        with gzip.open(ROOT/ep['trace'],'rt') as fd:frames=list(map(json.loads,fd))
        track=Decoder(theta);history=History()
        for f,l in zip(frames,ep['labels']):
            us=f['allies'];vs=f['visible_enemies'];_,guess=track.step(us,vs);xs=history.step(us,vs,guess)
            for e,x in xs.items():
                X.append(x);Y.append(l[e][1]/30);S.append(ep['seed']);G.append(min(eligible(vs[e],u) for u in us.values())<=1.)
    return np.asarray(X,'f'),np.asarray(Y,'f'),np.array(S),np.array(G)
def train():
    torch.set_num_threads(2);x,y,s,g=collect();X=torch.tensor(x);Y=torch.tensor(y)
    hold=np.array([int(hashlib.sha256(str(i).encode()).hexdigest()[:8],16)%5==0 for i in s])
    def fit(all_data,steps):
        torch.manual_seed(21);rng=np.random.default_rng(23)
        model=nn.Sequential(nn.Linear(x.shape[1],64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,2))
        opt=torch.optim.AdamW(model.parameters(),lr=.0025)
        ids=np.arange(len(x)) if all_data else np.flatnonzero(~hold)
        w=.5+g[ids].astype(float);w/=w.sum();check=[]
        for i in range(1,steps+1):
            j=rng.choice(ids,384,p=w);z=model(X[j])
            loss=F.smooth_l1_loss(z[:,0],Y[j],beta=.2)+.12*F.binary_cross_entropy_with_logits(z[:,1],(Y[j]<=8/30).float())
            opt.zero_grad();loss.backward();opt.step()
            if not all_data and i%50==0:
                t=hold&g
                with torch.no_grad():
                    val=model(X[t]);mae=30.*(val[:,0]-Y[t]).abs().mean().item()
                    accuracy=((val[:,1]>=0)==(Y[t]<=8/30)).float().mean().item()
                    check.append((mae,i,accuracy))
        if all_data:
            tensors={}
            for k,i in enumerate((0,2,4)):
                tensors['w'+str(k)]=model[i].weight.detach().numpy().T.copy()
                tensors['b'+str(k)]=model[i].bias.detach().numpy().copy()
            np.savez_compressed(HERE/'clock.npz',**tensors)
        return check
    results=fit(False,600);mae,steps,acc=min(results);fit(True,steps)
    summary={'visible_enemy_states':len(y),'held_contact':int((hold&g).sum()),'held_constant_zero_mae':float(np.abs(30*y[hold&g]).mean()),'held_contact_mae':mae,'held_contact_ready_accuracy':acc,'steps':steps,'all_stages':results}
    (HERE/'clock_fit.json').write_text(json.dumps(summary,indent=1));print({k:v for k,v in summary.items() if k!='all_stages'})
if __name__=='__main__':train()
