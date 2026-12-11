"""Learn an abstention tree on the first actionable macro only. Declining consumes it for the game."""
import json,sys
sys.dont_write_bytecode=True
from pathlib import Path
from sklearn.tree import DecisionTreeRegressor
from value_features import describe
R=Path(__file__).resolve().parent
cases=json.loads((R/'audit_develop.json').read_text())['tree']['cases']
rows=[]
for case in cases:
    r=case['first']
    if not r:continue
    o=r['roles'];mode=o['skill'];dur=o['duration']
    f=describe(r['allies'],r['enemies'],(o['actor'],o['partner'],o['enemy']),mode,dur,r['step'])
    rows.append((case['seed'],f,int(case['new']=='win')-int(case['old']=='win')))
features=['actor_hp','target_hp','allies','enemies','turn','actor_gap','partner_gap','other_shooters','is_guard']
def train(rows):
    model=DecisionTreeRegressor(max_depth=2,min_samples_leaf=4,random_state=37)
    x=[[f[k] for k in features] for _,f,_ in rows]; model.fit(x,[y for _,_,y in rows])
    t=model.tree_;assign=model.apply(x)
    def node(i):
        if t.feature[i]>=0:
            return dict(feature=features[t.feature[i]],threshold=float(t.threshold[i]),left=node(t.children_left[i]),right=node(t.children_right[i]))
        outcomes=[y for (_,_,y),l in zip(rows,assign) if l==i]
        plus=outcomes.count(1);minus=outcomes.count(-1)
        return dict(accept=plus>0 and plus>=minus,gained=plus,lost=minus,n=len(outcomes))
    return node(0)
def accept(node,f):
    while 'feature' in node:
        node=node['left'] if f[node['feature']]<=node['threshold'] else node['right']
    return node['accept']
model=train(rows)
loo=[]
for seed,f,y in rows:
    kept=accept(train([r for r in rows if r[0]!=seed]),f)
    loo.append(dict(seed=seed,accept=kept,delta=y if kept else 0))
(R/'guard_tree.json').write_text(json.dumps(dict(tree=model,n=len(rows),leave_one_opening_out=loo),indent=2))
print(model, 'loo delta',sum(v['delta'] for v in loo))
