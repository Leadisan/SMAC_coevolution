"""Diagnostic shallow trees with episode holdout and explicit unknown leaves."""
import argparse,json
from pathlib import Path
import numpy as np
from sklearn.tree import DecisionTreeClassifier,export_text
from .learner import write,sha


def fit(study):
    result=[]
    for logfile in sorted((study/'train').glob('*/*/sampling/events.jsonl')):
        records=[json.loads(l) for l in logfile.read_text().splitlines()]
        for kind in ('initiation_label','local_boundary_label'):
            rows=[r for r in records if r['event']==kind]
            # All steps in one complete game stay in the same split.
            train=[r for r in rows if r['episode_id']%5!=0 and r['label']!='unknown']
            test=[r for r in rows if r['episode_id']%5==0 and r['label']!='unknown']
            info={'run':str(logfile.parent.parent),'kind':kind,'training_rows':len(train),'validation_rows':len(test),'unknown_rows':sum(r['label']=='unknown' for r in rows),'used_in_runtime':False,'log_sha256':sha(logfile)}
            if not train:info['status']='insufficient_data';result.append(info);continue
            model=DecisionTreeClassifier(max_depth=4,min_samples_leaf=8,ccp_alpha=.01,random_state=1801)
            model.fit([r['features'] for r in train],[r['label'] for r in train])
            leaves=[]
            for n in range(model.tree_.node_count):
                if model.tree_.children_left[n]!=-1:continue
                counts=model.tree_.value[n][0];prob=counts/counts.sum();support=int(model.tree_.n_node_samples[n]);label=str(model.classes_[prob.argmax()])
                leaves.append({'node':n,'support':support,'confidence':float(prob.max()),'prediction':label if support>=16 and prob.max()>=.8 else 'unknown'})
            info.update(status='diagnostic_fitted',depth=model.get_depth(),leaves=leaves,rules=export_text(model,feature_names=['protected_hp','living_allies','visible_enemies','target_distance','elapsed_fraction']),validation_accuracy=float(model.score([r['features'] for r in test],[r['label'] for r in test])) if test else None)
            result.append(info)
    write(study/'boundary_trees.json',{'status':'complete','scope':'diagnostic; local predicate labels, not battle-win labels; no behavioral validation or runtime admission','trees':result})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);a=p.parse_args();fit(a.study)
