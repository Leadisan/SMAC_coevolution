from pathlib import Path
from importlib import import_module
from collections import Counter
import json,math
class Roster:
    def __init__(self,name,seed=None):
        self.cfg=json.loads(Path(__file__).with_name(name+'.json').read_text());self.seed=seed;self.inner=None
    def act(self,s,default):
        if self.inner is None:
            live=[u for u in s['allies'].values() if u['alive']];xy=[u['position'] for u in live]
            feat=dict(med=sum(u['unit_type_id']==54 for u in live),marauders=sum(u['unit_type_id']==51 for u in live),spread=max(math.dist(a,b) for a in xy for b in xy)>6)
            self.arm='champ'
            if feat['med']:
                votes=Counter()
                for seed,tree in self.cfg['trees'].items():
                    if self.seed and str(self.seed)!=seed:continue
                    name=tree.get('default') if 'default' in tree else tree['left' if feat[tree['feature']]<=tree['cut'] else 'right']
                    votes[name]+=1
                arms=self.cfg['arms'];self.arm=max(arms,key=lambda a:(votes[a],-arms.index(a)))
            self.inner=import_module(self.arm).TeamPolicy()
        acts,mode=self.inner.act(s,default);return acts,self.arm+'/'+mode
