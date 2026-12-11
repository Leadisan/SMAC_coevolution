"""Retain the confirmed Colossus guard; trial a sparse-support front-line case without it."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from micro import previous
import anchor
from cover_features import features
sys.path.insert(0,str(HERE.parents[1]/'curriculum_20261120/group'))
from group_policy import to_row
class TeamPolicy:
    def __init__(self,variant):
        self.base=previous.TeamPolicy();self.cover=anchor.TeamPolicy('tether');self.permit=None;self.prev={};self.initial_giant=None
    def act(self,payload,base):
        if self.permit is not None:
            orders=(self.cover if self.permit else self.base).act(payload,base);self.telemetry={'released':self.permit};return orders
        old=self.base.act(payload,base);new=self.cover.act(payload,base);r=to_row(payload);self.telemetry={'released':None}
        if self.initial_giant is None:self.initial_giant=any(v[0]==4 for v in r['allies'].values())
        if old!=new:
            i=next(i for i in range(5) if old[i]!=new[i]);a='u'+str(i);f=features(r,self.prev,a,old[i],new[i]);
            self.permit=f['giants']>0 or (not self.initial_giant and f['own_cd']<=8 and 1<=f['available_support']<=2)
            self.telemetry=dict(released=self.permit,actor=a,features=f)
        self.prev=r['allies'];return new if self.permit else old
