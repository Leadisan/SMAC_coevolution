from pathlib import Path
from importlib.util import module_from_spec,spec_from_file_location
from math import exp
import json
HERE=Path(__file__).resolve().parent
H=HERE.parents[2]
def load(n,p):
    s=spec_from_file_location(n,p);m=module_from_spec(s);s.loader.exec_module(m);return m
decoder=load('early_visible_follow',H/'opponent/tracker.py')
BETA=json.loads((H/'opponent/weights.json').read_text())['weights']
def describe(frame,old,feat,pred,b):
    a=b['subject'];e=b['target'];u=frame['allies'][a];foes=frame['visible_enemies']
    logits={k:sum(x*w for x,w in zip(row,BETA)) for k,row in feat[e].items()};mx=max(logits.values())
    probs={k:exp(z-mx) for k,z in logits.items()};p=probs[a]/sum(probs.values())
    old_u=(old['allies'].get(a) if old else None) or u
    return dict(bound_follow=int(pred[e]==a),bound_probability=round(p,2),all_follow=sum(t==a for t in pred.values()),
                just_damaged=round(max(0.,old_u[2]+old_u[3]-u[2]-u[3]),1),helper_focused=sum(t in b['helpers'] for t in pred.values()))
def track(trace,b):
    t=decoder.Decoder(BETA);old=None
    for f in trace[:b['step']]:
        feat,pred=t.step(f['allies'],f['visible_enemies'])
        if f['step']==b['step']:return describe(f,old,feat,pred,b)
        old=f
    raise ValueError('missing anchor')
