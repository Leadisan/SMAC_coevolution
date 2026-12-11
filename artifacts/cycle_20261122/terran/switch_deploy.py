"""Scenario-blind arbitration of matched-prefix intervention candidates."""
from importlib import import_module
from pathlib import Path
from statistics import median
import json,math
from champ import TeamPolicy as Champion
from switch_features import compact_state,features,prediction
class Controller:
    def __init__(self,name,seed=None):
        cfg=json.loads(Path(__file__).with_name(name+'.json').read_text())
        self.models=list(cfg['trees'].values()) if seed is None else [cfg['trees'][str(seed)]]
        def positive(node):
            return max(positive(node['left']),positive(node['right'])) if 'feature' in node else node['vote']
        self.arms=[a for a in cfg['arms'] if median([positive(m[a]) for m in self.models])>0]
        self.only_med=set(cfg['medical_only']);self.base=Champion();self.shadows={};self.chosen=None;self.t=0;self.spread=False
    def act(self,s,default):
        self.t+=1
        if self.chosen:
            choice=self.shadows[self.chosen];x,mode=choice.act(s,default);return x,self.chosen+'/'+mode
        original,mode=self.base.act(s,default)
        own,foes=compact_state(s)
        if self.t==1:
            xy=[v[1] for v in own.values()];self.spread=max(math.dist(x,y) for x in xy for y in xy)>6
            med=any(v[0]==54 for v in own.values())
            self.shadows={a:import_module(a).TeamPolicy() for a in self.arms if med or a not in self.only_med}
        accept=[]
        for a in list(self.shadows):
            sub,smode=self.shadows[a].act(s,default)
            if sub==original:continue
            f=features(own,foes,original,sub,self.t,self.spread)
            score=median([prediction(m[a],f) for m in self.models])
            if score>0:accept.append((-score,self.arms.index(a),a,sub,smode))
            else:del self.shadows[a]
        if accept:
            _,_,self.chosen,sub,smode=min(accept);self.shadows={self.chosen:self.shadows[self.chosen]};return sub,self.chosen+'/'+smode
        return original,'champ/'+mode
