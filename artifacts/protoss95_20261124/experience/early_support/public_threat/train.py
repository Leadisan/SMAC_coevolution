"""Paired whole-game learning with legal inferred threat, alongside unmodified geometry."""
from pathlib import Path
import json,gzip,sys,copy
HERE=Path(__file__).resolve().parent;S=HERE.parent;H=HERE.parents[2];ROOT=H.parents[1]
sys.path.insert(0,str(S))
import experiment as exp
from importlib.util import spec_from_file_location,module_from_spec
sp=spec_from_file_location('early_public_features',HERE/'features.py');m=module_from_spec(sp);sp.loader.exec_module(m);track=m.track
def main():
    f=exp.factorial;f.ARMS=exp.ARMS
    data=exp.n.read(S/'matrix.json')
    old=exp.n.read(S/'training_result.json')
    d=[r for r in data if r['seed']!=271200033]
    added={}
    traces={}
    for r in d:
        p=(ROOT/r['path']).with_name('trace.jsonl.gz')
        with gzip.open(p,'rt') as fd:traces[r['seed']]=[json.loads(x) for x in fd]
        new=track(traces[r['seed']],r['anchor']);added[r['seed']]=new;r['anchor']['features'].update(new)
    f.FIELDS={**exp.FIELDS,'bound_follow':[0],'bound_probability':[.2,.4,.65,.85],'all_follow':[0,1,2,3],'just_damaged':[2,15,30],'helper_focused':[0,1,2]}
    oof=[]
    for s in sorted({r['split'] for r in d}):
        t=f.train([r for r in d if r['split']!=s])
        for r in d:
            if r['split']==s:oof.append((r['outcome']=='win',r['outcomes'][exp.choose(t,r['anchor']['features'])]=='win'))
    model=f.train(d);metrics=f.metrics(oof);train=f.performance(d,lambda r:exp.choose(model,r['anchor']['features']))
    true=exp.n.read(S/'pressure_targets.json')['events']
    pred=[(added[q['seed']]['bound_follow'],int(q['at_entry'])) for q in true if q['seed'] in added]
    audit={'n':len(pred),'correct':sum(x==y for x,y in pred),'true_positive':sum(x and y for x,y in pred),'false_positive':sum(x and not y for x,y in pred)}
    gains=metrics['wins']-metrics['baseline_wins']
    prior=old['oof']['wins']-old['oof']['baseline_wins']
    result=dict(training=train,leave_group_out=metrics,reference_oof=old['oof'],label_check=audit,model=model,
                qualified=gains>=max(2,prior+2),gate='leave-one-development-source-out: at least two net wins above both original and geometry-only tree')
    exp.n.write(HERE/'fit.json',result)
    if result['qualified']:exp.n.write(HERE/'tree.json',model)
    print(result,flush=True)
if __name__=='__main__':main()
