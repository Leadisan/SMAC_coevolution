from baseline_outlook import *
from collections import Counter
import json,gzip,random
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
def main():
    gs=[(HERE.parents[1]/'races_20261121/zerg/games',('refine','devB','devC','devD')),(HERE/'games',('D','V')),(HERE.parent/'zerg/games',('train','refine','blinddev','dev'))]
    files={}
    for root,sets in gs:
        for part in sets:
            for f in sorted((root/part/'forecast').glob('*/result.json')):
                d=json.loads(f.read_bytes());files[d['seed']]=f
    X=[];Y=[];S=[];W=[]
    for seed,p in sorted(files.items()):
        d=json.loads(p.read_bytes());h=Outlook();rows=json.load(gzip.open(p.parent/'trace.gz','rt'))
        for t,al,en,act,_ in rows:
            feats=h.observe(frame(al,en))
            if t%2==0:
                X.append(feats);Y.append(int(d['outcome']=='win'));S.append(seed);W.append(1/len(rows))
    X,Y,S,W=np.array(X),np.array(Y),np.array(S),np.array(W);held=S%7==4
    models=[];summary=[]
    for seed in [37,211,907]:
        m=RandomForestClassifier(n_estimators=28,max_depth=6,min_samples_leaf=28,max_features=.75,n_jobs=2,random_state=seed)
        m.fit(X[~held],Y[~held],sample_weight=W[~held]);v=m.predict_proba(X[held])[:,1]
        summary.append(dict(seed=seed,train_scenes=len(set(S[~held])),held_scenes=len(set(S[held])),held_states=int(held.sum()),brier=float(np.average((Y[held]-v)**2,weights=W[held])),baseline_brier=float(np.average((Y[held]-np.average(Y[~held],weights=W[~held]))**2,weights=W[held])),auc=roc_auc_score(Y[held],v,sample_weight=W[held])))
        trees=[]
        for k in m.estimators_:
            t=k.tree_;v=t.value[:,0];v=v[:,-1]/np.maximum(v.sum(-1),1e-12)
            trees.append([t.feature.tolist(),t.threshold.tolist(),t.children_left.tolist(),t.children_right.tolist(),v.tolist()])
        models.append(trees)
    p=HERE/'outlook_frozen.json';d=dict(training=summary,models=models)
    if p.exists():assert d==json.loads(p.read_bytes())
    else:p.write_text(json.dumps(d,separators=(',',':'))+'\n')
    print(summary)
if __name__=='__main__':main()
