"""Fit action rankings from matched native development prefixes, including verified one-step changes."""
from world_features import HERE,np
import json,torch
from torch import nn
torch.set_num_threads(2)
class Rank(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.player=nn.Linear(dim,40)
        self.team=nn.Linear(160,32)
        self.out=nn.Linear(32,1)
    def forward(self,x):
        a=self.player(x).relu()*(x.abs().sum(-1,keepdim=True)>0)
        u,v=a[:,:5],a[:,5:]
        pooled=torch.cat([u.mean(1),u.amax(1),v.mean(1),v.amax(1)],1)
        return self.out(self.team(pooled).relu())[:,0]
def train(d,seed,prefix):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    x,z,y,w,s,c=[torch.from_numpy(d[k].astype('float32')) for k in ('x','z','y','w','s','c')]
    groups=d['s'];train=np.flatnonzero(groups%7!=2);test=np.flatnonzero(groups%7==2)
    net=Rank(x.shape[-1]);opt=torch.optim.AdamW(net.parameters(),lr=.0012,weight_decay=.01)
    for epoch in range(13):
        ids=rng.permutation(train)
        for b in range(0,len(ids),192):
            ix=ids[b:b+192];p=net(x[ix])-net(z[ix]);margin=.75*y[ix]
            loss=((p-margin).square()*w[ix]*(.65+.55*y[ix].abs())).mean()
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
    with torch.no_grad():
        pred=torch.cat([net(x[t:t+128])-net(z[t:t+128]) for t in range(0,len(x),128)]).numpy()
    def score(ix):
        if not len(ix):return {}
        target=.75*d['y'][ix];p=pred[ix];m=np.abs(target)>.05
        return {'n':len(ix),'informative':int(m.sum()),'rmse':float(np.sqrt(np.mean((target-p)**2))),'zero_rmse':float(np.sqrt(np.mean(target**2))),'direction_accuracy':float(np.mean((p[m]>0)==(target[m]>0))) if m.any() else None}
    layers=[net.player,net.team,net.out]
    np.savez(HERE/f'{prefix}prefer_{seed}.npz',**{f'w{i}':v.weight.detach().numpy().T for i,v in enumerate(layers)},**{f'b{i}':v.bias.detach().numpy() for i,v in enumerate(layers)})
    return dict(seed=seed,train_starts=len(set(groups[train])),held_starts=len(set(groups[test])),held=score(test),exact_only=score(test[d['c'][test]==1]))
if __name__=='__main__':
    import sys
    prefix='fresh_' if '--fresh-only' in sys.argv else ''
    d=dict(np.load(HERE/(prefix+'preference_samples.npz')));out=[train(d,s,prefix) for s in (37,211,907)]
    (HERE/(prefix+'preference_training.json')).write_text(json.dumps(out,indent=2)+'\n');print(out)
