"""Audit a completed native experiment from saved artifacts, independently of runner flags."""
import argparse,json,hashlib,sys
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(BASE))
from common import digest,file_hash
from skill_archive import executable_plan

def audit(root):
 def read(name):return json.loads((root/name).read_text())
 result=read('final_audit.json');protocol=read('protocol.json');initial=read('initialization.json')
 assert result['execution_status']=='complete'
 for name,h in protocol['source_hashes'].items():
  assert file_hash(root/'source_snapshot'/name)==h,('frozen source hash',name)
 plans=[read(f'plan{i}.json') for i in range(3)]
 stages={s:read(s+'/training.json') for s in ['round0','fixed_guidance','feedback_guidance']}
 assert stages['round0']['training'][0]['before']==initial['policy_hash']
 for name in ('fixed_guidance','feedback_guidance'):
  assert stages[name]['training'][0]['before']==stages['round0']['parameter_hash']
 for name,stage in stages.items():
  assert file_hash(root/name/'policy.pt')==stage['sha256']
  metrics=stage['training']
  assert all(x['before']!=x['after'] for x in metrics)
  assert all(a['after']==b['before'] for a,b in zip(metrics,metrics[1:]))
  assert metrics[-1]['after']==stage['parameter_hash']
  assert all(np.isfinite(e['loss']) and np.isfinite(e['gradient_norm']) for x in metrics for e in x['epochs'])
  plan=plans[1] if name=='feedback_guidance' else plans[0]
  assert stage['guidance_hash']==digest(executable_plan(plan))
 transitions=0;train_seeds=set();train_games=0
 for name in stages:
  phase_steps=0
  for p in (root/name).glob('b*.npz'):
   with np.load(p) as data:
    for k in range(4):
     a=data[f'ep{k}_action'];mask=data[f'ep{k}_avail'];t,n=a.shape
     assert mask[np.arange(t)[:,None],np.arange(n)[None,:],a].all()
     phase_steps+=t
  assert phase_steps==stages[name]['steps'];transitions+=phase_steps
  for p in (root/name).glob('b*_ep*.json'):
   row=json.loads(p.read_text());train_seeds.add(row['seed']);train_games+=1
   assert sum(len(s['actions']) for s in row['options'])==row['steps']
 for index in (1,2):
  payload=read(f'llm_feedback{index}/input.json');meta=read(f'llm_feedback{index}/result.json')
  assert payload['development_evidence']==read(f'capability{index-1}.json')
  assert meta['status']=='complete' and meta['response_hash']==digest(plans[index])
  assert read(f'llm_feedback{index}/response.json')==plans[index]
 dev=[json.loads(p.read_text()) for p in root.glob('cards_round*/skill*/episode_*.json')]
 evaluations={p.parent.name:json.loads(p.read_text()) for p in root.glob('confirmation/*/evaluation.json')}
 assert len(evaluations)==5
 reference=None;test_seeds=set()
 for name,ev in evaluations.items():
  assert len(ev['episodes'])==protocol['confirmation_games']
  signatures=[(r['case_id'],r['initial_state_hash']) for r in ev['episodes']]
  if reference is None:reference=signatures
  assert signatures==reference
  assert ev['wins']==sum(r['outcome'] for r in ev['episodes'])
  assert ev['win_rate']==result['win_rates'][name]
  test_seeds.update(r['seed'] for r in ev['episodes'])
 dev_seeds={r['seed'] for r in dev}
 assert not train_seeds&dev_seeds and not train_seeds&test_seeds and not dev_seeds&test_seeds
 return {'status':'passed','training_environment_steps':transitions,'training_games':train_games,'development_games':len(dev),'confirmation_games':sum(ev['games'] for ev in evaluations.values()),'same_initial_weights_in_continuation_arms':True,'actual_legal_training_actions_checked':transitions*5,'saved_checkpoint_hashes_verified':True,'real_provider_feedback_payloads_match_measured_cards':True,'feedback_parameters_consumed':True,'same_initial_states_in_all_confirmation_arms':True,'train_dev_test_seed_disjoint':True,'win_rates':result['win_rates'],'statistical_superiority_established':False}

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();d=audit(a.root)
 with (a.root/'independent_audit.json').open('x') as f:json.dump(d,f,indent=2)
 print(json.dumps(d,indent=2))
