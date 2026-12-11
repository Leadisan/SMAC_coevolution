"""A deployment may switch once, when a code policy first proposes a different legal action."""
import importlib.util
import json
import math
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import archive_tree as archive
ROOT=archive.ROOT
OLD=archive.OLD
def attrs(allies,foes,old,new,step,composition):
    ids=[i for i,(a,b) in enumerate(zip(old,new)) if a!=b]
    a=allies['u'+str(ids[0])];i=ids[0];t='e'+str(new[i]-6);keep='e'+str(old[i]-6)
    nr=min((math.dist(a[1],v[1]) for v in foes.values()),default=100)
    return {**composition,'step':step,'alive':len(allies),'visible':len(foes),'nchange':len(ids),
            'actor':a[0],'actor_hp':a[2]+a[3],'cd':a[4], 'gap':nr,
            'toattack':int(new[i]>=6),'fromattack':int(old[i]>=6),
            'target_hp':foes[t][2]+foes[t][3] if t in foes else 500,
            'old_hp':foes[keep][2]+foes[keep][3] if keep in foes else 500,
            'target_type':foes[t][0] if t in foes else -1,
            'allied_hp':sum(v[2]+v[3] for v in allies.values()),
            'can_follow':sum(v>=6 and v==new[i] for v in old)}
def slim(s,key):
    return {a:[v['unit_type_id'],v['position'],v['health'],v['shield'],v.get('weapon_cooldown_loops')] for a,v in s[key].items() if v.get('alive',True)}
def rule_matches(f,r):
    return r['key']=='always' or ((f[r['key']]<=r['limit'])==r['below'])
def child(arm):
    lock=archive.read(OLD/'arms'/f'{arm}.json');p=ROOT/lock['module']
    sp=importlib.util.spec_from_file_location('feedback_candidate_'+arm,p);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
    return m.TeamPolicy(lock['variant'])
class TeamPolicy:
    def __init__(self,variant):
        self.rules=archive.read(HERE/'learned_gates.json')[variant]['rules']
        self.active={r['arm']:child(r['arm']) for r in self.rules};self.chosen=None
        self.baseline=archive.giant.Incumbent();self.four=self.baseline.option
        self.step=0;self.comp=None;self.telemetry={}
    def act(self,payload,base):
        self.step+=1;s=payload['state'];prior=self.baseline.original.act(payload,base)
        if self.chosen is not None:return self.four.act(payload,self.chosen.act(payload,base))
        allies=slim(s,'allies');foes=slim(s,'visible_enemies')
        if self.comp is None:self.comp=archive.features(list(allies.values()))
        actions={};feats={}
        for arm,c in self.active.items():
            alt=c.act(payload,base.copy())
            if alt!=prior:
                actions[arm]=alt;feats[arm]=attrs(allies,foes,prior,alt,self.step,self.comp)
        out=prior
        for r in self.rules:
            arm=r['arm']
            if arm in feats and rule_matches(feats[arm],r):
                self.chosen=self.active[arm];out=actions[arm];self.telemetry={'chosen':arm,'step':self.step};break
        for arm in actions:self.active.pop(arm)
        return self.four.act(payload,out)
