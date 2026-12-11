"""Audit early actionable prefixes on exactly the registered training scenarios, grouped by SC2 seed."""
from fit_outcome import examples,fit,predict,SEEDS,P
import json,numpy as np

def main():
    ids=set(json.loads((P/'outcome_model.json').read_text())['scene_ids']); ex=[g for g in examples() if g[0] in ids]; assert len(ex)==len(ids)
    output=[]
    for fold in range(4):
        train=[g for g in ex if g[0]%4!=fold];test=[g for g in ex if g[0]%4==fold];mods=[fit(train,s) for s in SEEDS];prior=np.mean([g[1] for g in train]);splits={}
        for key,k in [('step1',1),('step1_to19',7),('after_step19',None)]:
            b=[];c=[]
            for _,y,x in test:
                x=x[:k] if k else x[7:]
                if not len(x):continue
                p=np.mean([predict(m,x) for m in mods],axis=0);b.append(float(np.mean((p-y)**2)));c.append(float((prior-y)**2))
            splits[key]=dict(n=len(b),brier=float(np.mean(b)),constant=float(np.mean(c)))
        output.append(splits)
    (P/'outcome_early_audit.json').write_text(json.dumps(dict(folds=output,used_exact_frozen_scene_count=len(ids),every_third_decision=True),indent=2)); print(output)
if __name__=='__main__':main()
