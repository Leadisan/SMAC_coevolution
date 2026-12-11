import json
from pathlib import Path
from features import compact,features,proposed_relay
from join_line import TeamPolicy as Baseline
from volley_return import TeamPolicy as Ground
from contest_heal import TeamPolicy as Medical

def leaf(tree,x):
    while "feature" in tree:
        tree=tree["le"] if x[tree["feature"]]<=tree["at"] else tree["gt"]
    return tree["use"]

class Layered:
    tree_enabled=False
    guard=None
    def __init__(self):
        self.base=Baseline();self.alt=None;self.choice=None;self.previous=None
        self.tree=json.loads(Path(__file__).with_name("tree.json").read_text())["tree"] if self.tree_enabled else None
    def act(self,state,default):
        plain,mode=self.base.act(state,default.copy());f=compact(state)
        actions=plain.copy()
        if self.tree_enabled:
            if self.alt is None:
                self.alt=Medical() if any(u[0]==54 for u in f["allies"].values()) else Ground()
            other,alt_mode=self.alt.act(state,default.copy())
            choice_mode=None
            if self.choice is None and actions!=other:
                x=features(f,actions,other)
                self.choice=leaf(self.tree,x)
                choice_mode="tree_accept_" if self.choice else "tree_keep_"
            if self.choice:
                actions=other;mode=alt_mode
            if choice_mode:
                mode=choice_mode+mode
        if self.guard is not None:
            match=proposed_relay(f,actions,self.previous,self.guard)
            if match:
                actor,partner,target=match
                actions=actions.copy();actions[int(actor[1:])]=6+int(target[1:])
                mode=f"relay_{partner}_{actor}_{target}_"+mode
        self.previous=dict(allies=f["allies"],enemies=f["enemies"],actions=actions.copy())
        return actions,mode
