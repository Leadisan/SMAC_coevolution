"""Final policy choices on each pair's common first 512 native training steps."""
from pathlib import Path
import json
import numpy as np
from route_runtime import HERE,RoutePolicy,sha

def evaluate(rows,policy):
    chosen=0
    probabilities=[]
    changes=0
    for r in rows:
        raw=np.asarray(r['base_logits'],np.float32)
        mask=np.asarray(r['mask'],bool)
        lower=np.asarray(r['lower_mask'],bool)
        logits=raw.copy()
        if policy is not None:
            correction=policy.weight @ np.asarray(r['route_features'],np.float32)+policy.bias
            logits+=correction[:11]
            logits[lower]+=correction[11]
        masked=np.where(mask,logits,-1e9)
        p=np.exp((masked-masked.max()).astype(np.float64))
        probabilities.append(float(p[lower].sum()/p.sum()))
        argmax=int(np.argmax(masked))
        chosen+=bool(lower[argmax])
        changes+=argmax!=int(np.argmax(np.where(mask,raw,-1e9)))
    return dict(eligible_states=len(rows),greedy_selected_improving=int(chosen),
                changed_frozen_greedy=int(changes),mean_probability_improving=round(float(np.mean(probabilities)),6))
def run():
    results={}
    for seed in (171,172,173):
        dirs={a:HERE/a/f'seed-{seed}' for a in ('control','revised')}
        initial={a:d/'batches/b1.jsonl' for a,d in dirs.items()}
        assert sha(initial['control'])==sha(initial['revised'])
        rows=[r for r in map(json.loads,initial['control'].read_text().splitlines()) if r['route_eligible']]
        assert rows
        result={a:evaluate(rows,RoutePolicy.load(d/'policy.json')) for a,d in dirs.items()}
        result['frozen']=evaluate(rows,None)
        result['source_hash']=sha(initial['control'])
        results[str(seed)]=result
    data=dict(scope='In-sample common first on-policy batch, paired sampling per seed. Probabilities describe the frozen final heads on identical input states, without independent environment transitions.',results=results)
    (HERE/'common_training_probe.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(data))
if __name__=='__main__':
    run()
