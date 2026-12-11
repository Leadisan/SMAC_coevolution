import json,sys
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(BASE))
from common import digest,file_hash
from skill_archive import executable_plan

root=Path(sys.argv[1]);read=lambda p:json.loads((root/p).read_text())
result=read('final_audit.json');protocol=read('protocol.json');parent=Path(protocol['parent'])
assert result['execution_status']=='complete'
old,new=read('old_plan.json'),read('exploration_plan.json')
stages={n:read(n+'/training.json') for n in ('fixed_guidance','revised_exploration')}
assert stages['fixed_guidance']['training'][0]['before']==stages['revised_exploration']['training'][0]['before']
total=0
for name,stage in stages.items():
 assert file_hash(root/name/'policy.pt')==stage['sha256']
 assert stage['guidance_hash']==digest(executable_plan(new if name=='revised_exploration' else old))
 steps=0
 for p in (root/name).glob('b*.npz'):
  with np.load(p) as d:
   for i in range(4):
    a=d[f'ep{i}_action'];mask=d[f'ep{i}_avail'];t,n=a.shape
    assert mask[np.arange(t)[:,None],np.arange(n)[None,:],a].all();steps+=t
 assert steps==stage['steps'];total+=steps
 assert all(a['after']==b['before'] for a,b in zip(stage['training'],stage['training'][1:]))
 assert all(np.isfinite(e['loss']) and np.isfinite(e['gradient_norm']) for batch in stage['training'] for e in batch['epochs'])
assert read('llm_feedback/input.json')['development_evidence']==read('capability.json')
assert read('llm_feedback/response.json')==read('deployment_plan.json')
assert read('llm_feedback/result.json')['status']=='complete'
ev={p.parent.name:json.loads(p.read_text()) for p in (root/'confirmation').glob('*/evaluation.json')};assert len(ev)==3
ref=[(r['case_id'],r['initial_state_hash']) for r in next(iter(ev.values()))['episodes']]
for e in ev.values():assert [(r['case_id'],r['initial_state_hash']) for r in e['episodes']]==ref
new_cases={r['case_id'] for e in ev.values() for r in e['episodes']}
old_cases={r['case_id'] for p in (parent/'confirmation').glob('*/evaluation.json') for r in json.loads(p.read_text())['episodes']}
assert not new_cases&old_cases
assert set(stages['revised_exploration']['guidance_consumed']['skills'][i]['entropy_coef'] for i in range(3))=={.01}
out={'status':'passed','real_training_steps':total,'training_games':sum(len(list((root/n).glob('b*_ep*.json'))) for n in stages),'development_games':24,'confirmation_games':sum(e['games'] for e in ev.values()),'same_initial_checkpoint':True,'changed_entropy_consumed':True,'native_legal_training_actions_checked':total*5,'paired_initial_states_match':True,'test_cases_disjoint_from_parent':True,'real_feedback_uses_actual_development_card':True,'win_counts':result['win_counts']}
with (root/'independent_audit.json').open('x') as f:json.dump(out,f,indent=2)
print(json.dumps(out,indent=2))
