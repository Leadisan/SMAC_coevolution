"""Recheck V7.1 reports through the third planning round, using both branches' R4 training receipts.
Run from the project root with PYTHONPATH=. baselines/.venv-marl/bin/python -B paper_coev/reviews/20261218_v71_comparison/check_dev.py
Does not read final_confirm, blind or OOD results.
"""
from pathlib import Path
from collections import Counter
import sys,json,hashlib,itertools
import numpy as np
from paper_coev.coev_v52b.stats import effect
from paper_coev.coev_v52b.stats import compare
from paper_coev.protocol import assert_paired
r=Path('paper_coev/runs/bicoskill_v71_1m_s1900').resolve()
def read(p):return json.loads((r/p).read_text())
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
proto=read('protocol.json')
prev={proto['init_backbone_sha']: ('base',0)}
assert sha(proto['init_backbone']) in prev
for tag in ('auto','coev'):
 n=m=s=0
 for i in range(1,5):
  sl=read(f'skills/{tag}_r{i}/receipt.json')
  dl=read(f'successors/{tag}_succ_r{i}/train_log.json')
  rl=read(f'successors/{tag}_succ_r{i}/receipt.json')
  assert sha(rl['ckpt'])==rl['final_sha']==dl['final_sha']
  assert sha(sl['primary_ckpt'])==sl['primary_sha']
  old,steps=prev[dl['init_sha']]
  a,b=sl['total_native_steps'],rl['total_native_steps']
  assert a==sum(sl['ledger'].values()) and b==sum(rl['ledger'].values())
  n+=a;m+=b;s+=sum(rl['trial_steps_by_skill'].values())
  prev[dl['final_sha']]=(dl['tag'],steps+b)
  print(dl['tag'],'from',old,steps+b,a,b,sl['team_actor_updates_primary'],sl['team_actor_updates_support'])
 print(tag,n,m,n+m,'ctrl',s)
def ev(p):
 d=read(p)
 assert len(d['episodes'])==d['n']==150 and [int(x['won']) for x in d['episodes']]==d['outcomes'] and sum(d['outcomes'])==d['wins']
 assert d['panel_sha256']==proto['panels']['dev_'+('confirm' if 'conf' in str(p) else 'explore')+'_150']
 return d
def matched(a,b):
 assert_paired(a,b)
 z=compare(a['outcomes'],b['outcomes'])
 return f"{a['wins']}−{b['wins']}  +{z['saved']}/−{z['lost']}  Δ={z['net']:+d} CI={z['paired_ci95_pp']} p={z['p']:.4f}"
def cell(e):return e['planner_telemetry']['opening_cell']
def action(e):return e['planner_telemetry']['actions_sha256']
def detail(a,b):
 print('overall',matched(a,b))
 for c in sorted({cell(e) for e in a['episodes']}):
  pairs=[(x,y) for x,y in zip(a['episodes'],b['episodes']) if cell(x)==c]
  print(c,len(pairs),sum(x['won'] for x,y in pairs),sum(y['won'] for x,y in pairs),sum(x['won'] and not y['won'] for x,y in pairs),sum(y['won'] and not x['won'] for x,y in pairs))
proposals=read("decisions/replan_coev_r1.json")["candidate_plans"]
assert proposals[0]["rules"]==proposals[2]["rules"]
for panel in ['conf','exp']:
 print('---',panel)
 auto=[ev(f'auto_evals/r{i}_bare_{panel}.json') for i in range(1,5)]
 alt=ev('fresh_evals/auto_r4_final/bare_'+panel+'.json')
 print('R4 repeated',matched(auto[3],alt), 'actions differ', sum(action(x)!=action(y) for x,y in zip(auto[3]['episodes'],alt['episodes'])))
 co=[ev(f'fresh_evals/coev_r{i}/bare_{panel}.json') for i in range(1,4)]
 act=ev(f'replan_evals/coev_r1/{panel}_cand_1.json')
 co3=ev(f'replan_evals/coev_r3/{panel}_cand_0.json')
 print('bare', [d['wins'] for d in auto],[d['wins'] for d in co])
 print('CO1 plan vs auto4')
 detail(act,alt)
 print('co1 vs auto1 bare',matched(co[0],auto[0]))
 print('CO1 plan vs auto1',matched(act,auto[0]))
 print('CO1 plan vs co1 bare')
 detail(act,co[0])
 print('CO3 plan vs co3 bare',matched(co3,co[2]))
 print('CO3 plan vs CO1 plan',matched(co3,act))
 print('co1 skill only vs co1 bare',matched(ev(f'replan_evals/coev_r1/{panel}_cand_0.json'),co[0]))
 print('co1 add rally',matched(act,ev(f'replan_evals/coev_r1/{panel}_cand_0.json')))
 print('CO1 skills fired',Counter(tuple(x['planner_telemetry']['skills_triggered']) for x in act['episodes']))
 print('CO3 skills fired',Counter(tuple(x['planner_telemetry']['skills_triggered']) for x in co3['episodes']))
 a=ev(f'fresh_evals/k0_base/bare_{panel}.json')
 b=ev(f'replan_evals/coev_r1/{panel}_cand_2.json')
 c=co[0]
 d=ev(f'replan_evals/coev_r1/{panel}_cand_0.json')
 for z in (a,b,c,d):assert_paired(a,z)
 print('same opening-contact rule, initial backbone',matched(b,a),'R1',matched(d,c))
 print('paired difference in skill effects',effect(np.array(d['outcomes'])-c['outcomes']-b['outcomes']+a['outcomes']))
 print('R1 auto bare vs coev bare')
 detail(auto[0],co[0])
for p in sorted(r.glob('fresh_evals/coev_r[123]/single_coev*_exp.json')):
 d=ev(p); base=ev(p.with_name('bare_exp.json'))
 print(p.parent.name,p.name[:14],matched(d,base),sum(e['planner_telemetry']['any_skill_triggered'] for e in d['episodes']),sum(action(x)!=action(y) for x,y in zip(d['episodes'],base['episodes'])))

for i in range(1,4):
 plans=read(f'decisions/replan_coev_r{i}.json')['candidate_plans']
 for idx,cp in enumerate(plans):
  z=ev(f'replan_evals/coev_r{i}/conf_cand_{idx}.json')
  print('R%d candidate %d'%(i,idx),cp['successor_id'],[rule['skill_id'] for rule in cp['rules']],z['wins'])

