from pathlib import Path
import json,os
import numpy as np
import torch
from torch import nn
HERE=Path(__file__).resolve().parent
def fit(seed,X,Y,M,S):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);torch.set_num_threads(2)
    # Independent held-out opening seeds, shared across fits. All derive from development.
    eligible=np.nonzero(S%7!=3)[0];test=np.nonzero(S%7==3)[0]
    net=nn.Sequential(nn.Linear(X.shape[-1],64),nn.ReLU(),nn.Linear(64,48),nn.ReLU(),nn.Linear(48,3))
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0007)
    for epoch in range(8):
        ids=rng.permutation(eligible)
        for start in range(0,len(ids),192):
            batch=ids[start:start+192];x=torch.from_numpy(X[batch].astype('float32'))
            y=torch.from_numpy(Y[batch].astype('float32'));m=torch.from_numpy(M[batch].astype('float32'))
            z=net(x);loss=nn.functional.smooth_l1_loss(z[:,:,:2],y[:,:,:2],beta=.30,reduction='none')
            loss=(loss*m[:,:,:2]*(1+.28*torch.clamp(y[:,:,:2],0,3))).sum()/m[:,:,:2].sum().clamp_min(1)
            shot=nn.functional.binary_cross_entropy_with_logits(z[:,:,2],y[:,:,2],reduction='none')
            loss+=.35*(shot*m[:,:,2]).sum()/m[:,:,2].sum().clamp_min(1)
            opt.zero_grad();loss.backward();opt.step()
    errors=np.zeros(3);counts=np.zeros(3)
    with torch.no_grad():
        for i in range(0,len(test),192):
            ids=test[i:i+192];z=net(torch.from_numpy(X[ids].astype('float32'))).numpy()
            err=np.abs(z-Y[ids]);err[:,:,2]=(z[:,:,2]>0)!=Y[ids,:,2]
            errors+=(err*M[ids]).sum(axis=(0,1));counts+=M[ids].sum(axis=(0,1))
    layers=[net[0],net[2],net[4]]
    np.savez(HERE/f'native_world_{seed}.npz',**{f'w{i}':v.weight.detach().numpy().T for i,v in enumerate(layers)},**{f'b{i}':v.bias.detach().numpy() for i,v in enumerate(layers)})
    return dict(seed=seed,train_starts=len(np.unique(S[eligible])),held_starts=len(np.unique(S[test])),train_steps=len(eligible),held_steps=len(test),
                held_health_damage_MAE=(errors[:2]/counts[:2]*24).tolist(),held_shot_accuracy=1-errors[2]/counts[2])
if __name__=='__main__':
    data=np.load(HERE/'native_world_train.npz');x,y,m,s=[data[k] for k in ['features','y','mask','seeds']]
    results=[]
    for seed in [37,211,907]:
        results.append(fit(seed,x,y,m,s));print(results[-1],flush=True)
    (HERE/'native_world_training.json').write_text(json.dumps(results,indent=2)+'\n')
