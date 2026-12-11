"""Episode-level witness for future model feedback; no extra model usage."""
from pathlib import Path
import json
base=Path(__file__).resolve().parent
root=base.parents[2]
def collect(arm):
 rows={"observations":{},"actions":{},"choices":{}}
 for line in (root/'artifacts/coevolution_start_v2_20261116/development'/arm/'events.jsonl').open():
  e=json.loads(line)
  if e.get('episode')!=6:continue
  if e['event']=='step':rows['actions'][e['step']-1]=e['actions']
  if e['event']=='skill_observation':rows['observations'][e['step']]=e['payload']
  if e['event']=='skill_step':rows['choices'][e['step']]=e
 return rows
a,b=map(collect,'AB');i=20
assert all(a['actions'][t]==b['actions'][t] for t in range(i))
assert all(a['observations'][t]==b['observations'][t] for t in range(i+1))
s=b['observations'][i]['state']
actors=[f'u{k}' for k in range(5)]
hp=lambda actor:(s['allies'][actor]['health']+s['allies'][actor]['shield'])/(s['allies'][actor]['max_health']+s['allies'][actor]['max_shield'])
primary=min([k for k in actors if s['allies'][k]['alive']],key=hp)
changes=[dict(actor=k,A_action=a['actions'][i][j],B_action=b['actions'][i][j]) for j,k in enumerate(actors) if a['actions'][i][j]!=b['actions'][i][j]]
w={'case':'D6-S20','observed_prefix_equal':True,'decision_step_0_based':i,'sc2_loop':b['choices'][i]['game_loop'],'protected_lowest_hp':primary,'first_joint_action_changes':changes,'per_unit':{k:{'A_action':a['actions'][i][j],'B_action':b['actions'][i][j],'retreat_role_B':k in b['choices'][i]['retreat_units'],'retreat_reason':b['choices'][i]['retreat_actions'].get(k,{}).get('reason')} for j,k in enumerate(actors)},'known_error_in_model_reading':'conflated protected and changed actor','causal_game_error':'unknown'}
(base/'verified_witness.json').write_text(json.dumps(w,indent=2))
print(primary,changes)
