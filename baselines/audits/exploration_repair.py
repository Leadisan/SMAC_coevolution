"""Test a GPT exploration proposal from development failures on a fresh panel."""
import json,sys,time,os,copy,argparse
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(BASE))
from common import runtime_env,save,digest,file_hash
from resource_gate import require_idle
from skill_ppo import load,train,evaluate,capability_card
from skill_archive import executable_plan,extract_options
from llm_interface import request,validate_contract
from ood_benchmark import FilteredSMACv2Env,panel
from scoreboard import paired,wilson
from independent_game_eval import evaluate_fresh

def run(parent,out):
 # Wait only on this task's known completed evaluation; never stop another run.
 deadline=time.monotonic()+1800
 while not (parent/'final_audit.json').exists():
  if time.monotonic()>deadline:raise TimeoutError('parent did not complete')
  time.sleep(10)
 while True:
  try:gate=require_idle(True);break
  except BlockingIOError:time.sleep(2)
 os.environ.update(runtime_env());out.mkdir(parents=True,exist_ok=False)
 plan_path=BASE/'runs/gpt_repair_exploration_v4/response.json';new=validate_contract(json.loads(plan_path.read_text()))
 meta=json.loads((plan_path.parent/'result.json').read_text());assert meta['status']=='complete' and meta['response_hash']==digest(new)
 old=json.loads((parent/'plan2.json').read_text());assert executable_plan(old)!=executable_plan(new),'GPT proposed no executable exploration change'
 checkpoint=parent/'feedback_guidance/policy.pt';steps=8192;seed=2101;start=time.monotonic()
 protocol={'scope':'exploratory follow-up after development stagnation','parent':str(parent),'starting_checkpoint_sha256':file_hash(checkpoint),'requested_steps_each':steps,'training_seed':seed,'plan_provenance':str(plan_path.parent),'proposal_uses_only_development_data':True,'test_panel':'main_test cases 32..63; never used in parent','confirmation_games_each':32,'gate':gate,'script_sha256':file_hash(__file__),'rejected_proposals':['gpt_repair_exploration_v2: description/numeric mismatch','gpt_repair_exploration_v3: description/numeric mismatch'],'interface_correction':'exact reward formula and bounds explicitly supplied','reset_protocol':'SC2_RequestRestartGame_between_cases'}
 save(out/'protocol.json',protocol);save(out/'old_plan.json',old);save(out/'exploration_plan.json',new)
 models={};training={}
 for name,plan in [('fixed_guidance',old),('revised_exploration',new)]:
  model=load(checkpoint);e=FilteredSMACv2Env(race='protoss',suite='train',seed=seed)
  try:training[name]=train(e,model,plan,steps,out/name,seed)
  finally:e.close()
  models[name]=model
 def ev(model,plan,cases,path,fixed=None):
  return evaluate_fresh(model,plan,cases,path,fixed)
 dev=panel('protoss','development',8)
 cards=[ev(models['revised_exploration'],new,dev,out/f'development/skill{z}',z) for z in range(3)]
 capability=capability_card(cards,new);archive=extract_options(cards,new,out/'revised_exploration/policy.pt',out/'skill_archive.json')
 capability['observed_option_contracts']=[{k:s[k] for k in ('skill_id','observed_support','segments','mean_health_change')} for s in archive['skills']]
 save(out/'capability.json',capability)
 final=request({'phase':'deployment_after_exploration_test','previous_plan':new,'development_evidence':capability,'previous_evidence':json.loads((parent/'capability1.json').read_text()),'request':'Use the actual new development outcomes to update deployment routing if warranted and propose the next training hypothesis. Exploratory parameter changes need not be validated improvements; clearly distinguish speculation from observed capabilities. Test outcomes are not supplied.'},out/'llm_feedback',meta['model_requested'])
 save(out/'deployment_plan.json',final)
 cases=panel('protoss','main_test',64)[32:];evaluations={}
 for name,model,plan in [('fixed_guidance',models['fixed_guidance'],old),('revised_old_router',models['revised_exploration'],old),('revised_new_router',models['revised_exploration'],final)]:
  evaluations[name]=ev(model,plan,cases,out/'confirmation'/name)
 ref=[(e['case_id'],e['initial_state_hash']) for e in evaluations['fixed_guidance']['episodes']]
 for value in evaluations.values():assert [(e['case_id'],e['initial_state_hash']) for e in value['episodes']]==ref
 bundles={n:{'env_balance':'smacv2_original','suite_name':'main_test_fresh32','training_seed':seed,'protocol_hash':digest(protocol),'obs_mode':'team_shared_public_skill_assignment_local_actor','prior_source':'same_RL_checkpoint_GPT_guidance','env_steps_budget':steps,'episodes':e['episodes']} for n,e in evaluations.items()}
 comparisons={f'{a}_to_{b}':paired(bundles[a],bundles[b]) for a,b in [('fixed_guidance','revised_new_router'),('revised_old_router','revised_new_router')]}
 result={'execution_status':'complete','requested_steps_each':steps,'actual_training_steps':{n:t['steps'] for n,t in training.items()},'training_games':{n:len(list((out/n).glob('b*_ep*.json'))) for n in training},'initial_checkpoint_identical':training['fixed_guidance']['training'][0]['before']==training['revised_exploration']['training'][0]['before'],'exploration_parameters_changed':True,'guidance_consumed':training['revised_exploration']['guidance_hash']==digest(executable_plan(new)),'second_feedback_executable_change':executable_plan(new)!=executable_plan(final),'deployment_router_changed':old['routing']!=final['routing'],'development_wins':[e['wins'] for e in cards],'win_counts':{n:[e['wins'],e['games']] for n,e in evaluations.items()},'win_rates':{n:e['win_rate'] for n,e in evaluations.items()},'wilson95':{n:wilson(e['wins'],e['games']) for n,e in evaluations.items()},'paired_comparisons':comparisons,'statistical_superiority_established':False,'seconds':time.monotonic()-start}
 save(out/'final_audit.json',result);print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('parent',type=Path);p.add_argument('output',type=Path);a=p.parse_args();run(a.parent,a.output)
