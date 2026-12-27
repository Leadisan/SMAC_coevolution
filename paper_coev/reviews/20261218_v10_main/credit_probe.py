"""Synthetic contract checks. No environment, training, inference, or blind test access."""
from pathlib import Path
import json
import numpy as np
from paper_coev.coev_v10.contracts import WEIGHTS,transition,helpers
from paper_coev.coev_v10.test_v10 import state
from copy import deepcopy
out=Path(__file__).resolve().parent
s=state()
s.update(visible=np.array([True,True,False]),enemy_hp=np.array([.88,.7,0]))
s['shoot']=np.array([[1,0,0],[0,1,0],[0,0,0]],dtype=bool)
n=deepcopy(s)
n['enemy_hp'][1]-=.25
c=dict(lead=0,helpers=[1],target=1,agents=[0],second=True)
w=dict(reward={k:int(k in ('protect','reentry')) for k in WEIGHTS})
def reward(acts):
    score,raw=transition(s,n,c,np.array(acts),w)
    return dict(score=score,**dict(zip(WEIGHTS,map(float,raw))))
r=dict(lead_targets_enemy_0_helper_targets_enemy_1=reward([6,7,1]),
       lead_stops_helper_targets_enemy_1=reward([1,7,1]),
       lead_attacks_helper_stops=reward([6,1,1]))
assert r['lead_targets_enemy_0_helper_targets_enemy_1']['reentry']>0
assert r['lead_attacks_helper_stops']['reentry']==0
assert r['lead_stops_helper_targets_enemy_1']['reentry']==0
s['utypes']=np.array([0,0,0])
r['melee_fallback_with_no_melee']=helpers(s,0,'melee')
assert len(r['melee_fallback_with_no_melee'])==1
print(r)
(out/'credit_probe.json').write_text(json.dumps(r,indent=2)+'\n')
