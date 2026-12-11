"""Optimize probability of a winning leaf over the observed same-prefix native rollout tree."""
from pathlib import Path
import json,numpy as np,torch
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
torch.set_num_threads(2)
D=np.load(HERE/'prefixes.npz');X=torch.tensor(D['x']);OK=torch.tensor(D['valid']);owners=D['owners'];pa,br=map(torch.from_numpy,D['paths'].transpose(2,0,1));uses=torch.from_numpy(D['mask'])
lo=D['leaf_owner'];wy=torch.tensor(D['win']).float();branches=torch.from_numpy(D['flat']);tar=torch.tensor(D['target']).float();panels=D['panels'];n=len(panels)
def hard(logits):
    choices=logits.argmax(-1);consistent=((choices[pa]==br)|(uses==0)).all(1).float()
    result=torch.zeros(n);result.index_add_(0,torch.tensor(lo),consistent*wy);return result.numpy().astype(int)
default=np.zeros(n,int)
for k in range(n):
    j=next(i for i in np.flatnonzero(lo==k) if np.all((D['paths'][i,:,1]==0)|(D['mask'][i]==0)))
    default[k]=D['win'][j]
def fit(train,hidden,steps,penalty,seed):
    torch.manual_seed(seed)
    own=train[owners]
    vals=X[torch.tensor(own)[:,None]&OK&torch.tensor(np.arange(X.shape[1])>0)[None,:]]
    mean=vals.mean(0);sd=vals.std(0).clamp(min=.16);z=((X-mean)/sd).clamp(-6,6)
    model=nn.Sequential(nn.Linear(z.shape[2],hidden),nn.Tanh(),nn.Linear(hidden,1))
    with torch.no_grad():model[2].weight.mul_(.2);model[2].bias.fill_(-.75)
    opt=torch.optim.AdamW(model.parameters(),lr=.012,weight_decay=.02)
    sel=torch.tensor(train[lo]);ef=torch.tensor(train[owners[D['flat'][:,0]]]);node_train=torch.tensor(own)
    # Only descendant outcomes of training openings contribute gradients.
    base_weights=np.where(np.char.find(panels.astype(str),'big')>=0,.50,1.0).astype('f')
    leaf_w=torch.from_numpy(base_weights[lo]);node_w=torch.from_numpy(base_weights[owners])
    def logit():
        raw=model(z).squeeze(-1);return torch.cat([torch.zeros_like(raw[:,:1]),raw[:,1:]],1).masked_fill(~OK,-1e4)
    for it in range(steps):
        logits=logit();lp=F.log_softmax(logits,1);pr=(lp[pa,br]*uses).sum(-1).exp()
        utility=(pr[sel]*wy[sel]*leaf_w[sel]).sum()/base_weights[train].sum()
        # Auxiliary paired labels use the two descendants' default continuation.
        margin=logits[branches[:,0],branches[:,1]];d=tar[ef]
        aux=(F.smooth_l1_loss(margin[ef],1.7*d-.2,reduction='none')*(.35+d.abs())).mean()
        pcost=((1-lp[node_train,0].exp())*node_w[node_train]).mean()
        loss=-utility+.13*aux+penalty*pcost;opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
    with torch.no_grad():
        pred=logit().detach();out={f'w{i}':model[j].weight.detach().numpy().T for i,j in enumerate([0,2])}
        out.update({f'b{i}':model[j].bias.detach().numpy() for i,j in enumerate([0,2])},mean=mean.numpy(),sd=sd.numpy())
    return pred,out
def counts(vals,fold):
    delta=vals[fold]-default[fold];return dict(n=int(fold.sum()),wins=int(vals[fold].sum()),reference=int(default[fold].sum()),
                        gain=int((delta>0).sum()),cost=int((delta<0).sum()))
def main():
    folds=np.unique(panels);logs=[];conf=[(8,25,.035),(12,45,.055),(20,60,.06)]
    for h,steps,risk in conf:
        vals=np.zeros(n,int)
        for j,p in enumerate(folds):
            test=panels==p;pred,_=fit(~test,h,steps,risk,740);vals[test]=hard(pred)[test]
        detail={p:counts(vals,panels==p) for p in folds}
        full=np.char.find(panels,'big')<0
        score=float((vals-default)[full].sum()+.45*(vals-default)[~full].sum()-.2*sum(max(0,r['cost']-r['gain']) for r in detail.values()))
        logs.append(dict(config=[h,steps,risk],cv=counts(vals,np.ones(n,bool)),full=counts(vals,full),groups=detail,score=score))
    best=max(logs,key=lambda v:v['score']);models={};preds=[]
    for i,seed in enumerate((740,741,742)):
        pred,mdl=fit(np.ones(n,bool),*best['config'],seed);preds.append(pred)
        for k,arr in mdl.items():models['m'+str(i)+'_'+k]=arr
    final=hard(torch.stack(preds).mean(0));np.savez_compressed(HERE/'branch_model.npz',**models)
    report=dict(criterion='exact terminal wins on held-out seed panels; all compared hyperparameters shown',folds=logs,selected=best,training=counts(final,np.ones(n,bool)),n_seeds=n)
    (HERE/'fit.json').write_text(json.dumps(report,indent=1));print(best['config'],best['cv'],best['full'],report['training'],flush=True)
if __name__=='__main__':main()
