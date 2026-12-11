"""Two actual RL rounds + measured skill cards + tool-free LLM feedback.

A research pilot; full-game latent skills are evaluated before calling them
reusable Options. Concurrent execution requires explicit single-CPU mode.
"""
import argparse,copy,json,os,time
from pathlib import Path
import numpy as np
import torch
from common import ROOT,save,digest,file_hash,runtime_env
from ood_benchmark import FilteredSMACv2Env,panel
from skill_ppo import SkillPolicy,train,evaluate,capability_card,load
from llm_interface import request,validate_contract
from resource_gate import require_idle
from skill_archive import extract_options,executable_plan
from scoreboard import paired,wilson

def eval_at(model,plan,cases,race,study,out,fixed=None):
 e=FilteredSMACv2Env(race=race,suite=cases[0]['suite'],study=study,seed=0,cases=cases)
 try: return evaluate(e,model,plan,len(cases),out,fixed)
 finally: e.close()

def run(a):
 gate=require_idle(a.allow_concurrent_cpu); started=time.monotonic();os.environ.update(runtime_env()); torch.manual_seed(a.seed)
 out=a.output; out.mkdir(parents=True,exist_ok=False)
 code={p.name:file_hash(p) for p in ROOT.glob('*.py')}
 protocol={'schema':'closed-loop-pilot-v1','model':a.model,'race':a.race,'training_seed':a.seed,'requested_steps_per_round':a.steps,'rounds':2,'development_games_per_skill':a.dev_games,'confirmation_games':a.test_games,'initialization':'random','human_rule_or_expert_used':False,'env_balance':'smacv2_original','obs_mode':'local_actor_with_team_public_skill_assignment','scope':'integration and preliminary effect; not a formal multi-seed superiority result','source_hashes':code,'resource_gate':gate}
 save(out/'protocol.json',protocol)
 init=json.loads((ROOT/'protocols/initial_request.json').read_text()); init['environment']['race']=a.race
 if a.initial_plan:
  plan0=validate_contract(json.loads(a.initial_plan.read_text())); save(out/'plan0.json',plan0)
  provenance=json.loads((a.initial_plan.parent/'result.json').read_text())
  if provenance.get('status')!='complete' or provenance.get('response_hash')!=digest(plan0) or provenance.get('model_requested')!=a.model:raise ValueError('initial plan lacks matching completed provider provenance')
  save(out/'initial_plan_source.json',{'path':str(a.initial_plan),'sha256':file_hash(a.initial_plan)})
 else:
  plan0=request(init,out/'llm_initial',a.model); save(out/'plan0.json',plan0)
 e=FilteredSMACv2Env(race=a.race,suite='train',seed=a.seed)
 try:
  dims=e.get_env_info(); model=SkillPolicy(dims['obs_shape'],dims['state_shape'],dims['n_agents'],dims['n_actions'])
  init_hash=model.fingerprint(); save(out/'initialization.json',{'policy_hash':init_hash,'dimensions':dims})
  t0=train(e,model,plan0,a.steps,out/'round0',a.seed)
 finally: e.close()
 dev=panel(a.race,'development',a.dev_games); skill_evals=[]
 for z in range(3): skill_evals.append(eval_at(model,plan0,dev,a.race,'main',out/f'cards_round0/skill{z}',z))
 card0=capability_card(skill_evals,plan0)
 archive0=extract_options(skill_evals,plan0,out/'round0/policy.pt',out/'skill_archive0.json')
 card0['observed_option_contracts']=[{k:s[k] for k in ('skill_id','contract','observed_support','segments','mean_health_change')} for s in archive0['skills']]
 save(out/'capability0.json',card0)
 plan1=request({'phase':'feedback_revision','previous_plan':plan0,'development_evidence':card0,'request':'Revise routing and next-round exploration from measured evidence, preserving IDs. Do not claim unmeasured capabilities.'},out/'llm_feedback1',a.model)
 save(out/'plan1.json',plan1)
 # Equal-budget continuation with old guidance distinguishes feedback from extra RL.
 control=copy.deepcopy(model); guided=copy.deepcopy(model)
 training=[]
 for name,m,plan in [('fixed_guidance',control,plan0),('feedback_guidance',guided,plan1)]:
  e=FilteredSMACv2Env(race=a.race,suite='train',seed=a.seed+1000)
  try: training.append(train(e,m,plan,a.steps,out/name,a.seed+1000))
  finally: e.close()
 skill_evals=[]
 for z in range(3): skill_evals.append(eval_at(guided,plan1,dev,a.race,'main',out/f'cards_round1/skill{z}',z))
 card1=capability_card(skill_evals,plan1)
 archive1=extract_options(skill_evals,plan1,out/'feedback_guidance/policy.pt',out/'skill_archive1.json')
 card1['observed_option_contracts']=[{k:s[k] for k in ('skill_id','contract','observed_support','segments','mean_health_change')} for s in archive1['skills']]
 save(out/'capability1.json',card1)
 plan2=request({'phase':'feedback_revision','previous_plan':plan1,'development_evidence':card1,'previous_evidence':card0,'request':'Update deployment routing and future exploration proposal from actual changes. Test cases remain hidden.'},out/'llm_feedback2',a.model)
 save(out/'plan2.json',plan2)
 # All selection is complete before touching confirmation. No further updates.
 cases=panel(a.race,'main_test',a.test_games); evaluations={}
 for name,m,p in [('K0P0',model,plan0),('K0P2',model,plan2),('K1P0',guided,plan0),('K1P2',guided,plan2),('fixed_guidance_P0',control,plan0)]:
  evaluations[name]=eval_at(m,p,cases,a.race,'main',out/'confirmation'/name)
 # Require actual paired initial states, not just a shared seed.
 pairs=list(evaluations.values()); ref=[(r['case_id'],r['initial_state_hash']) for r in pairs[0]['episodes']]
 for e in pairs[1:]:
  if [(r['case_id'],r['initial_state_hash']) for r in e['episodes']]!=ref: raise RuntimeError('initial state mismatch: cannot report paired result')
 values={k:v['win_rate'] for k,v in evaluations.items()}
 costs=[]
 initial_meta=a.initial_plan.parent/'result.json' if a.initial_plan else out/'llm_initial/result.json'
 for path in [initial_meta,out/'llm_feedback1/result.json',out/'llm_feedback2/result.json']:
  meta=json.loads(path.read_text());costs.append({'result_path':str(path),'sha256':file_hash(path),**meta})
 tokens=sum(c.get('usage',{}).get('input_tokens',0)+c.get('usage',{}).get('output_tokens',0) for c in costs)
 dev_steps=sum(json.loads(p.read_text())['steps'] for p in out.glob('cards_round*/skill*/episode_*.json'))
 bundles={}
 for name,ev in evaluations.items():
  actual=t0['steps']+(training[0]['steps'] if name=='fixed_guidance_P0' else training[1]['steps'] if name.startswith('K1') else 0)
  bundle={'algorithm':name,'commit_sha':'local_source_manifest:'+digest(code),'env_balance':'smacv2_original','suite_name':'main_test','training_seed':a.seed,'env_steps_budget':a.steps*(1 if name.startswith('K0') else 2),'actual_env_steps':actual,'obs_mode':'team_shared_public_skill_assignment_local_actor','prior_source':'llm_guidance_random_neural_initialization','wall_clock_sec':time.monotonic()-started,'llm_tokens':tokens,'protocol_hash':digest(protocol),'checkpoint_hash':ev['policy_hash'],'episodes':ev['episodes'],
   'fairness_ledger':{'information':{'actor':'local observation, agent ID, skill ID','planner':'mean own health and union visible enemies','critic':'global state training only'},'prior':{'human_expert':False,'model_requested':a.model,'provider_reported_snapshot':None},'interaction':{'actual_train_steps':actual,'development_steps_campaign':dev_steps,'imagined_steps':0},'selection':{'training_seed':a.seed,'confirmation_used_for_selection':False,'latent_skills':3,'feedback_rounds':2},'deployment':{'tokens_campaign_total_shared':tokens,'llm_calls':len(costs),'online_llm_calls_per_game':0,'router':'compiled deterministic routing from GPT output','hardware':'CPU, one SC2 process'}}}
  save(out/'confirmation'/name/'result_bundle.json',bundle);bundles[name]=bundle
 comparisons={f'{left}_to_{right}':paired(bundles[left],bundles[right]) for left,right in [('K0P0','K0P2'),('K1P0','K1P2'),('fixed_guidance_P0','K1P2'),('K0P0','K1P2')]}
 save(out/'paired_comparisons.json',comparisons);save(out/'llm_account.json',{'tokens':tokens,'calls':costs})
 changes={'initial_to_round0':init_hash!=model.fingerprint(),'round0_to_round1':model.fingerprint()!=guided.fingerprint(),'executable_plan0_to_plan1':executable_plan(plan0)!=executable_plan(plan1),'executable_plan1_to_plan2':executable_plan(plan1)!=executable_plan(plan2),'routing0_to_routing2':plan0['routing']!=plan2['routing']}
 result={'execution_status':'complete','claims':{'real_lower_training':True,'real_llm_feedback':True,'feedback_consumed_by_second_rl_round':True,'independent_confirmation':True,'generalization_tested':False,'statistical_superiority_established':False},'changes':changes,'win_rates':values,'wilson95':{k:wilson(v['wins'],v['games']) for k,v in evaluations.items()},'paired_comparisons':comparisons,'interaction':values['K1P2']-values['K1P0']-values['K0P2']+values['K0P0'],'actual_training_steps':[t0['steps']]+[t['steps'] for t in training],'llm_model_requested':a.model,'llm_tokens':tokens,'seconds':time.monotonic()-started}
 save(out/'final_audit.json',result); print(json.dumps(result,indent=2))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--initial-plan',type=Path);p.add_argument('--model',default='gpt-6-astra');p.add_argument('--race',choices=['protoss','terran','zerg'],default='protoss');p.add_argument('--seed',type=int,default=101);p.add_argument('--steps',type=int,default=16384);p.add_argument('--dev-games',type=int,default=16);p.add_argument('--test-games',type=int,default=64);p.add_argument('--allow-concurrent-cpu',action='store_true');a=p.parse_args();run(a)
