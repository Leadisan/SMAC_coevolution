"""Only development split; constructing evidence does not depend on held-out outcomes."""
from pathlib import Path
import json,gzip,hashlib
base=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def trial(arm,k):
 path=base.parent/'eval/games/development'/arm/f'scene-{k:03d}'
 mark=read(path/'completed.json');t=path/f"attempt-{mark['attempt']}"
 r=read(t/'result.json');assert r['split']=='development' and r['status']=='complete'
 assert hashlib.sha256((t/'result.json').read_bytes()).hexdigest()==mark['result_sha256']
 return r,t
cards={'split':'development only','scenes':8,'train_seeds':[171,172,173]}
ref=[trial('rule',k)[0] for k in range(1,9)]
cards['rule_wins']=sum(x['episode']['outcome']=='win' for x in ref)
cards['fields']='wins vector by seed; gains/losses are seed×episode relative to rule; reset/scorable counts weak accepted-attack cooldown-reset proxy, not hits; hp_cost=-sum(component_safety)/active owner steps'
for arm in ('control','guided'):
 for sched in ('old','injured'):
  wins=[]; gains=losses=ready=nreset=active=0;cost=0.;unexposed=0
  for seed in cards['train_seeds']:
   w=0
   for k in range(1,9):
    r,t=trial(f'{sched}_{arm}_{seed}',k);assert r['initial_state_sha256']==ref[k-1]['initial_state_sha256']
    won=r['episode']['outcome']=='win'; rw=ref[k-1]['episode']['outcome']=='win'
    w+=won;gains+=won and not rw;losses+=rw and not won
    seen=False
    with gzip.open(t/'trajectory.jsonl.gz','rt') as f:
     for line in f:
      e=json.loads(line)
      if e['owner'] is not None:
       seen=True;active+=1;ready+=bool(e['scorable_ready']);nreset+=bool(e['ready_attack_reset']);cost-=e['component_safety']
    unexposed+=not seen
   wins.append(w)
  cards[f'{arm}_{sched}']={'wins':wins,'gains':gains,'losses':losses,'reset/scorable':[nreset,ready],'hp_cost':round(cost/active,5) if active else None,'no_invocations_per_24':unexposed}
# Include the sequence the skill was actually proposed to learn.
cmp=json.loads((base/'development_move_return.json').read_text())
for sched in ('old','injured'):
 for lib in ('control','guided'):
  rows=cmp[f'{sched}_{lib}'];cards[f'{lib}_{sched}']['returns_after_move/moved/invocations']=[sum(r.get(k,0) for r in rows) for k in ('later_bound_attack_and_reset','with_cooldown_move','invocations')]
(base/'deploy/cards.json').write_text(json.dumps(cards,ensure_ascii=False,indent=2));print(json.dumps(cards))
