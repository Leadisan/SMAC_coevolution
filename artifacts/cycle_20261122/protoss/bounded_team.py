"""Preserve native attack pursuit for melee and avoid disrupting the release already held by a ready front."""
from public import *
from teamwork import load,scattered
def accept(branch,row,old,new,meta):
    if branch=='lure_pulse':
        return old[idx(meta['actor'])]>=6
    members=meta.get('members',[]);return len(members)>=3 and all(row['allies'][a][0] in (4,74) for a in members if a in row['allies'])
class Opening:
    def __init__(self):
        self.base=load('protected_quorum').TeamPolicy('protected_quorum');self.child=None;self.take=None
    def act(self,payload,base):
        row=to_row(payload)
        if self.child is None:
            ag=list(row['allies'].values());team=[v[0] for v in ag];wide=scattered(team,team.count(74),[v[1] for v in ag])
            self.branch='lure_pulse' if wide else 'wave_press';self.child=load('lure_support' if wide else 'isolate_wave').TeamPolicy(self.branch)
        if self.take is not None:
            o=(self.child if self.take else self.base).act(payload,base);self.telemetry={'branch':self.branch,'take':self.take};return o
        old=self.base.act(payload,base);alt=self.child.act(payload,base);self.telemetry={}
        if old==alt:return old
        self.take=accept(self.branch,row,old,alt,self.child.telemetry)
        self.telemetry={'branch':self.branch,'take':self.take,'detail':self.child.telemetry};return alt if self.take else old
class TeamPolicy:
    def __init__(self,variant):
        self.open=Opening();self.duel=load('last_team').TeamPolicy('duel_team');self.duel.base=self.open
    def act(self,payload,base):
        out=self.duel.act(payload,base);self.telemetry={'upper':self.open.telemetry,'endgame':self.duel.telemetry};return out
