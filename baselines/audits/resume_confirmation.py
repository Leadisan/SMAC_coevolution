"""Resume the real pilot after training and development completed.

Uses saved policies and development cards. Never retrains or selects on tests.
Interrupted provider attempts remain on disk and are explicitly counted.
"""
import argparse,json,os,sys,time,shutil,traceback
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(BASE))
import torch
from common import save,file_hash,digest,runtime_env
from resource_gate import require_idle
from skill_ppo import load,evaluate
from skill_archive import executable_plan
from llm_interface import request,validate_contract
from ood_benchmark import FilteredSMACv2Env,panel
from scoreboard import paired,wilson
from independent_game_eval import evaluate_fresh

def run(out):
 os.environ.update(runtime_env());gate=require_idle(True);start=time.monotonic()
 def read(p):return json.loads((out/p).read_text())
 protocol=read('protocol.json');plans=[read('plan0.json'),read('plan1.json')]
 stages={n:read(n+'/training.json') for n in ('round0','fixed_guidance','feedback_guidance')}
 models={}
 for n,t in stages.items():
  assert file_hash(out/n/'policy.pt')==t['sha256'];models[n]=load(out/n/'policy.pt')
  assert models[n].fingerprint()==t['parameter_hash']
 resume={'script_sha256':file_hash(__file__),'gate':gate,'interrupted_provider_attempts':[],'pid':os.getpid()}
 if not (out/'plan2.json').exists():
  target=out/'llm_feedback2'
  if target.exists():
   backup=out/('llm_feedback2_interrupted_'+str(int(time.time())));target.rename(backup)
   resume['interrupted_provider_attempts'].append({'path':str(backup),'usage_unknown':True})
  plan=request({'phase':'feedback_revision','previous_plan':plans[1],'development_evidence':read('capability1.json'),'previous_evidence':read('capability0.json'),'request':'Update deployment routing and future exploration proposal from actual changes. Test cases remain hidden.'},target,protocol['model'])
  save(out/'plan2.json',plan)
 plans.append(validate_contract(read('plan2.json')))
 save(out/('resume_manifest_'+str(int(time.time()))+'.json'),resume)
 count=protocol['confirmation_games'];race=protocol['race'];cases=panel(race,'main_test',count)
 arms=[('K0P0','round0',0),('K0P2','round0',2),('K1P0','feedback_guidance',0),('K1P2','feedback_guidance',2),('fixed_guidance_P0','fixed_guidance',0)]
 evaluations={}
 for name,model_name,plan_idx in arms:
  target=out/'confirmation'/name
  if (target/'evaluation.json').exists():
   ev=json.loads((target/'evaluation.json').read_text())
   assert ev['policy_hash']==models[model_name].fingerprint() and ev['plan_hash']==digest(plans[plan_idx])
  else:
   if target.exists():target.rename(target.with_name(name+'_interrupted_'+str(int(time.time()))))
   ev=evaluate_fresh(models[model_name],plans[plan_idx],cases,target)
  evaluations[name]=ev
 signatures=[(e['case_id'],e['initial_state_hash']) for e in evaluations['K0P0']['episodes']]
 for ev in evaluations.values():assert [(e['case_id'],e['initial_state_hash']) for e in ev['episodes']]==signatures,'paired initial state mismatch'
 source=Path(read('initial_plan_source.json')['path'])
 costs=[json.loads(p.read_text()) for p in (source.parent/'result.json',out/'llm_feedback1/result.json',out/'llm_feedback2/result.json')]
 tokens=sum(c['usage'].get('input_tokens',0)+c['usage'].get('output_tokens',0) for c in costs)
 bundles={}
 for name,model_name,plan_idx in arms:
  ev=evaluations[name];actual=stages['round0']['steps']+(0 if model_name=='round0' else stages[model_name]['steps'])
  bundle={'algorithm':name,'commit_sha':'local_source_manifest:'+digest(protocol['source_hashes']),'env_balance':'smacv2_original','suite_name':'main_test','training_seed':protocol['training_seed'],'env_steps_budget':protocol['requested_steps_per_round']*(1 if model_name=='round0' else 2),'actual_env_steps':actual,'obs_mode':'team_shared_public_skill_assignment_local_actor','prior_source':'llm_guidance_random_neural_initialization','wall_clock_sec':time.monotonic()-start,'llm_tokens':tokens,'protocol_hash':digest(protocol),'checkpoint_hash':ev['policy_hash'],'episodes':ev['episodes'],'cost_note':'Token total is a lower bound: interrupted provider attempts have unknown usage; wall_clock_sec is this resume process only.'}
  path=out/'confirmation'/name/'result_bundle.json'
  if not path.exists():save(path,bundle)
  bundles[name]=bundle
 comparisons={f'{a}_to_{b}':paired(bundles[a],bundles[b]) for a,b in [('K0P0','K0P2'),('K1P0','K1P2'),('fixed_guidance_P0','K1P2'),('K0P0','K1P2')]}
 values={k:v['win_rate'] for k,v in evaluations.items()}
 changes={'initial_to_round0':read('initialization.json')['policy_hash']!=stages['round0']['parameter_hash'],'round0_to_round1':stages['round0']['parameter_hash']!=stages['feedback_guidance']['parameter_hash'],'executable_plan0_to_plan1':executable_plan(plans[0])!=executable_plan(plans[1]),'executable_plan1_to_plan2':executable_plan(plans[1])!=executable_plan(plans[2]),'routing0_to_routing2':plans[0]['routing']!=plans[2]['routing']}
 result={'execution_status':'complete','claims':{'real_lower_training':True,'real_llm_feedback':True,'feedback_consumed_by_second_rl_round':True,'independent_confirmation':True,'generalization_tested':False,'statistical_superiority_established':False},'changes':changes,'win_rates':values,'wilson95':{k:wilson(v['wins'],v['games']) for k,v in evaluations.items()},'paired_comparisons':comparisons,'interaction':values['K1P2']-values['K1P0']-values['K0P2']+values['K0P0'],'actual_training_steps':[stages[n]['steps'] for n in ('round0','fixed_guidance','feedback_guidance')],'llm_model_requested':protocol['model'],'known_llm_tokens_lower_bound':tokens,'interrupted_provider_usage_unknown':True,'resume_seconds':time.monotonic()-start}
 result['reset_protocol']='SC2_RequestRestartGame_between_cases'
 interrupted=[{'path':str(p),'usage_unknown':True} for p in out.glob('llm_feedback*_interrupted_*')]
 save(out/'paired_comparisons.json',comparisons);save(out/'llm_account.json',{'known_tokens_lower_bound':tokens,'completed_calls':costs,'interrupted_attempts':interrupted});save(out/'final_audit.json',result)
 print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();run(a.output)
