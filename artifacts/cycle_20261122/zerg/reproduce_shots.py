"""Rebuild the original forecaster corpus and certify model equality by weight values, then audit ready-state calibration."""
from data import *
import datetime
path=D/'fit_shots.py';src=path.read_text()
head=src[:src.index('results=[]')]
lim=path.stat().st_mtime+2
head=head.replace('seen=set();XX=[];',f'paths=[p for p in paths if p.stat().st_mtime<={lim!r}];seen=set();XX=[];')
exec(compile(head,'original_native_release_pipeline','exec'))
assert len(Y)==191797 and sum(hold)==26672,(len(Y),sum(hold))
files={str(p.relative_to(D.parents[2])):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
meta=dict(training_results=files,n=len(Y),holdout=sum(hold).item(),heldout_seeds=sorted(set(se[hold].tolist())),seeds=[])
with threadpool_limits(limits=3):
 for seed in (17,43,81):
    def fit(mask):
        xx=X[mask];mu=xx.mean(0);std=np.maximum(xx.std(0),.15);a=MLPClassifier(hidden_layer_sizes=(48,24),alpha=.035,batch_size=512,learning_rate_init=.002,max_iter=12,random_state=seed);a.fit(np.clip((xx-mu)/std,-5,5),Y[mask]);return mu,std,a
    mu,sd,m=fit(~hold);xx=X[hold];y=Y[hold];pred=m.predict_proba(np.clip((xx-mu)/sd,-5,5))[:,1];heuristic=(xx[:,5]<=8) & (xx[:,39]>.5) & (xx[:,20]<.5)
    strata={}
    for n,mask in {'all':np.ones(len(y),bool),'ready':xx[:,5]<=8,'ready_attack':(xx[:,5]<=8)&(xx[:,19]>.5),'ready_move':(xx[:,5]<=8)&(xx[:,20]>.5),'ready_stop':(xx[:,5]<=8)&(xx[:,18]>.5),'hydra':xx[:,2]>.5,'ling':xx[:,1]>.5}.items():
        strata[n]=dict(n=int(mask.sum()),fired=int(y[mask].sum()),brier=float(np.mean((pred[mask]-y[mask])**2)),accuracy=float(np.mean((pred[mask]>.5)==y[mask])),rule_brier=float(np.mean((heuristic[mask].astype(float)-y[mask])**2)),rule_accuracy=float(np.mean(heuristic[mask]==y[mask])))
    mu,sd,full=fit(np.ones(len(Y),bool));saved=np.load(D/f'shot_{seed}.npz')
    max_diff=max(float(np.max(np.abs(x-saved[k]))) for k,x in [('mean',mu),('std',sd),*((f'w{i}',w) for i,w in enumerate(full.coefs_)),*((f'b{i}',b) for i,b in enumerate(full.intercepts_))])
    meta['seeds'].append(dict(seed=seed,all_weight_max_abs_error=max_diff,held_out_strata=strata));(D/'release_reconstruction.json').write_text(json.dumps(meta,indent=2));print(seed,max_diff,flush=True)
