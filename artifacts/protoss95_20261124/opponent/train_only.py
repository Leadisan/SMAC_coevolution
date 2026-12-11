import json,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import fit,fit_clock
H=Path(__file__).resolve().parent
def main():
    rows=fit.load();train=[r for r in rows if int(hashlib.sha256(str(r[0]).encode()).hexdigest()[:8],16)%5!=0]
    beta=None
    for i in range(3):beta=fit.fit(fit.unpack(train,beta))
    (H/'trainonly_pursuit.json').write_text(json.dumps(dict(training_episodes=len(train),weights=beta.tolist())))
    x,y,s,g=fit_clock.collect(beta.tolist());allowed={r[0] for r in train};ids=np.flatnonzero([k in allowed for k in s])
    torch.set_num_threads(2);torch.manual_seed(21);rng=np.random.default_rng(23)
    model=nn.Sequential(nn.Linear(x.shape[1],64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,2));opt=torch.optim.AdamW(model.parameters(),lr=.0025)
    w=.5+g[ids].astype(float);w/=w.sum();X=torch.tensor(x);Y=torch.tensor(y)
    steps=json.loads((H/'clock_fit.json').read_text())['steps']
    for i in range(steps):
        j=rng.choice(ids,384,p=w);z=model(X[j]);loss=F.smooth_l1_loss(z[:,0],Y[j],beta=.2)+.12*F.binary_cross_entropy_with_logits(z[:,1],(Y[j]<=8/30).float())
        opt.zero_grad();loss.backward();opt.step()
    tensors={}
    for k,i in enumerate((0,2,4)):
        tensors['w'+str(k)]=model[i].weight.detach().numpy().T.copy();tensors['b'+str(k)]=model[i].bias.detach().numpy().copy()
    np.savez_compressed(H/'clock_train_only.npz',**tensors)
if __name__=='__main__':main()
