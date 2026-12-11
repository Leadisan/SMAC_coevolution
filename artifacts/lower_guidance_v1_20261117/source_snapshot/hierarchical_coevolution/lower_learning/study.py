"""Frozen three-seed lower-learning ablation; real model proposal and SC2 runs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'SMAC_skills/sc2_skill_adapter')]
from hierarchical_coevolution import study as upper
from hierarchical_coevolution.llm_bridge import CodexJSONBridge
from .contract import SHARED_CONTRACT, REWARD_TEMPLATES, MAX_TOTAL_WEIGHT
from .task_spec import build_task_schema, compile_shaping, baseline_task, assert_matched_task
from .inference import Policy
from .sampler import Sampler
from bridge.config import load_config
from bridge.scenarios import generate_manifest, validate_manifest

read,write,sha=upper.read,upper.write,upper.sha
LEARNER_PY='/home/ubuntu/yunpan/miniconda3/envs/competition/bin/python'
SEEDS=[1701,1702,1703]
ARMS=['none','guided']


def sources():
    result=upper.execution_sources()
    for name in ('__init__.py','contract.py','inference.py','sampler.py','study.py','learner.py',
                 'task_spec.py','LOWER_TASK_INSTRUCTIONS.txt'):
        path=Path(__file__).parent/name
        result[str(path.relative_to(ROOT))]=sha(path)
    return result


def prepare(directory,dimensions):
    if directory.exists(): raise FileExistsError(directory)
    prior_hashes,prior_seeds,history=set(),set(),{}
    for path in (ROOT/'artifacts').rglob('*.json'):
        if 'manifest' not in path.name and path.name not in ('smoke.json','development.json','holdout.json',
                     'fresh.json','replication.json','confirmation.json','acceptance.json','screen.json','regression.json'):
            continue
        data=read(path)
        if not isinstance(data,dict) or 'env_args' not in data or 'episodes' not in data: continue
        validate_manifest(data)
        history[str(path.relative_to(ROOT))]=sha(path)
        prior_hashes.update(e['sha256'] for e in data['episodes'])
        prior_seeds.update(e['sc2_seed'] for e in data['episodes'])
    config=load_config(5,'protoss'); config['unit_balance']='native'
    manifests={}
    for name,count,seed in [(f'train_manifest_{s}',128,521000+2000*i) for i,s in enumerate(SEEDS)]+[
                           ('eval_manifest',16,527000)]:
        m=generate_manifest(config,count,seed)
        hs={e['sha256'] for e in m['episodes']}; ss={e['sc2_seed'] for e in m['episodes']}
        if hs&prior_hashes or ss&prior_seeds or len(hs)!=count: raise ValueError('Scenario overlap')
        manifests[name]=m; prior_hashes.update(hs); prior_seeds.update(ss)
    directory.mkdir(parents=True)
    protocol={'schema_version':1,'date':'2026-11-17','stage':'llm_tactical_reward_guidance_ablation',
              'environment':'SC2 4.10 native SMACv2 Protoss 5v5, 8 loops/step',
              'training_seeds':SEEDS,'arms':ARMS,'env_steps_per_arm_seed':1024,'batch_env_steps':256,
              'batches':4,'total_training_env_steps':6144,'evaluation_scenarios':16,'total_evaluation_games':112,
              'primary':'paired final guided-minus-none full-battle win rate, separately for each training seed',
              'secondary':'unchanged original rule reference; learned-option handoff resets rule memory',
              'task_contract':SHARED_CONTRACT,'reward_templates':REWARD_TEMPLATES,'max_total_weight':MAX_TOTAL_WEIGHT,
              'train_scope':'Only option-active transitions; all prefix/suffix and final partial steps count in budget.',
              'return_scope':'Finite-option reward. No credit through the subsequent rule continuation.',
              'boundary':'Intrinsic option end -> bootstrap 0; active rollout/time-limit truncation -> bootstrap 1; traces stop at every boundary.',
              'common_inputs':'Both arms receive same roles, explicit target IDs and visible team messages, never hidden enemies.',
              'learner':'minimal_shared_actor_ctde_ppo; independently implemented, not official MAPPO reproduction',
              'hyperparameters':{'hidden_sizes':[64,64],'epochs':4,'minibatch_size':128,'clip':.2,'gamma':.99,
                  'gae_lambda':.95,'entropy_coef':.01,'value_loss_coef':.5,'learning_rate':.0003,'max_grad_norm':.5,
                  'adam_eps':1e-5,'old_prediction_tolerance':1e-4,'cpu_threads':1},
              'dimensions':read(dimensions),'dimensions_source_sha256':sha(dimensions),
              'flags':upper.FLAGS,'execution_source_hashes':sources(),
              'manifests':{k:{'count':len(m['episodes']),'sha256':m['sha256']} for k,m in manifests.items()},
              'historical_manifests_checked':len(history),'new_scenarios_disjoint':True,
              'llm_model':'gpt-6-astra','llm_effort':'medium','maximum_llm_requests':2,
              'llm_inputs':'Only fixed public task and prior development failures; never this study evaluation.',
              'llm_parameters_trained':False,'automatic_policy_promotion':False,
              'selection':'Fixed final checkpoint after four batches; no holdout-based checkpoint selection or budget extension.',
              'limitations':['Short training initiation study; not convergence evidence','One map family',
                  'Only reward-guidance contribution isolated; no hand-designed shaping control',
                  '16 unique evaluation scenarios, not 48 independent scenarios per arm',
                  'Three training seeds and one LLM proposal; no model-proposal variability estimate',
                  'Environment-step matching is not matching visited states or active actor samples',
                  'No automatic skill admission or upper model weight update']}
    write(directory/'protocol.json',protocol)
    write(directory/'historical_manifest_hashes.json',history)
    write(directory/'tasks/none.json',baseline_task(SHARED_CONTRACT,REWARD_TEMPLATES))
    for name,m in manifests.items(): write(directory/(name+'.json'),m)
    for name in protocol['execution_source_hashes']:
        if name.endswith(('.py','.txt')):
            dest=directory/'source_snapshot'/name; dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes((ROOT/name).read_bytes())
    print(json.dumps({'prepared':str(directory),'training_steps':6144,'evaluation_games':112}),flush=True)


def check(directory):
    p=read(directory/'protocol.json')
    if p['execution_source_hashes']!=sources(): raise ValueError('Frozen executable source changed')
    for name,spec in p['manifests'].items():
        m=read(directory/(name+'.json')); validate_manifest(m)
        if m['sha256']!=spec['sha256']: raise ValueError('Frozen manifest changed')
    return p


def propose(directory,attempt):
    p=check(directory)
    if (directory/'tasks/guided.json').exists() or (directory/'train').exists(): raise ValueError('Already frozen')
    if attempt not in (1,2): raise ValueError('Request budget')
    previous=ROOT/'artifacts/coevolution_start_v2_20261116'
    upper.require_audit(previous,'development_audit.json',{'A':'development/A','B':'development/B'})
    payload={'shared_task_contract':SHARED_CONTRACT,'implemented_reward_templates':REWARD_TEMPLATES,
             'max_total_weight':MAX_TOTAL_WEIGHT,'training_env_steps_per_seed_arm':1024,
             'previous_development_only':upper.development_feedback(previous),
             'claim':'Choose bounded shaping weights; the common roles and option are researcher-fixed.'}
    result=CodexJSONBridge(model=p['llm_model'],effort=p['llm_effort'],timeout=180).request(
        kind='exploration_task',payload=payload,schema=build_task_schema(SHARED_CONTRACT,REWARD_TEMPLATES),
        output_dir=directory/'llm'/f'attempt{attempt}',
        instructions=(Path(__file__).parent/'LOWER_TASK_INSTRUCTIONS.txt').read_text(),approved=True)
    compiled=compile_shaping(result['response'],SHARED_CONTRACT,REWARD_TEMPLATES,max_total_weight=MAX_TOTAL_WEIGHT)
    assert_matched_task(read(directory/'tasks/none.json'),compiled)
    write(directory/'tasks/response.json',result['response']); write(directory/'tasks/guided.json',compiled)
    write(directory/'task_freeze.json',{'protocol_sha256':sha(directory/'protocol.json'),
          'none_sha256':sha(directory/'tasks/none.json'),'guided_sha256':sha(directory/'tasks/guided.json'),
          'response_sha256':sha(directory/'tasks/response.json'),'llm_result':str(directory/'llm'/f'attempt{attempt}'/'result.json')})
    print(json.dumps({'weights':compiled['SHAPING'],'usage':result['metadata']['usage']}),flush=True)


def frozen_task(directory,arm):
    frozen=read(directory/'task_freeze.json')
    if frozen['protocol_sha256']!=sha(directory/'protocol.json'): raise ValueError('Task protocol mismatch')
    for name in ('none','guided','response'):
        if sha(directory/'tasks'/(name+'.json'))!=frozen[name+'_sha256']: raise ValueError('Task changed')
    control,guided=read(directory/'tasks/none.json'),read(directory/'tasks/guided.json')
    assert_matched_task(control,guided)
    return control if arm=='none' else guided


def learn(*args):
    subprocess.run([LEARNER_PY,'-m','hierarchical_coevolution.lower_learning.learner',*map(str,args)],cwd=ROOT,check=True)


def initialize(directory):
    p=check(directory); d=p['dimensions']
    for seed in SEEDS:
        output=directory/'initial'/str(seed)
        if output.exists():
            if not (output/'checkpoint.pt').exists(): raise ValueError('Incomplete initialization')
            continue
        learn('init','--seed',seed,'--obs-dim',d['obs_dim'],'--state-dim',d['state_dim'],
              '--n-actions',d['n_actions'],'--output-dir',output)
    frozen={str(s):{name:sha(directory/'initial'/str(s)/name) for name in ('checkpoint.pt','policy.json')}
            for s in SEEDS}
    path=directory/'initialization_freeze.json'
    if path.exists():
        if read(path)!=frozen: raise ValueError('Initialization changed')
    else: write(path,frozen)


def require_idle_sc2():
    if subprocess.run(['pgrep','-x','SC2_x64'],stdout=subprocess.DEVNULL).returncode==0:
        raise RuntimeError('An SC2 process already exists; serial execution required')


def train(directory,seed,arm):
    if seed not in SEEDS or arm not in ARMS: raise ValueError('Undeclared training arm/seed')
    p=check(directory); task=frozen_task(directory,arm)
    require_idle_sc2()
    if (directory/'evaluation').exists(): raise ValueError('Training after evaluation forbidden')
    output=directory/'train'/str(seed)/arm; output.mkdir(parents=True,exist_ok=False)
    manifest=read(directory/f'train_manifest_{seed}.json')
    initial=directory/'initial'/str(seed)
    frozen=read(directory/'initialization_freeze.json')[str(seed)]
    if any(sha(initial/name)!=value for name,value in frozen.items()): raise ValueError('Initialization changed')
    write(output/'run.json',{'seed':seed,'arm':arm,'protocol_sha256':sha(directory/'protocol.json'),
         'manifest_sha256':manifest['sha256'],'weights':task['SHAPING'],
         'initial_checkpoint_sha256':sha(initial/'checkpoint.pt'),'initial_policy_sha256':sha(initial/'policy.json'),
         'task_sha256':sha(directory/'tasks'/(arm+'.json'))})
    sampler=Sampler(manifest,output/'sampling',seed,arm,task['SHAPING'])
    error=None; current=initial; updates=[]
    try:
        for batch in range(p['batches']):
            rollout=sampler.collect(Policy(current/'policy.json'),p['batch_env_steps'])
            b=output/f'batch_{batch}'; write(b/'rollout.json',rollout)
            learn('update','--checkpoint',current/'checkpoint.pt','--rollout',b/'rollout.json','--output-dir',b/'update')
            current=b/'update'; updates.append(read(current/'update.json'))
            print(json.dumps({'seed':seed,'arm':arm,'batch':batch,'env_steps':sampler.env_steps,
                              'active_steps':len(rollout['transitions']),'update':updates[-1]['status']}),flush=True)
    except BaseException as exc:
        error=f'{type(exc).__name__}: {exc}'; raise
    finally: sampler.close(error)
    if sampler.env_steps!=p['env_steps_per_arm_seed']: raise ValueError('Budget mismatch')
    write(output/'result.json',{'status':'complete','seed':seed,'arm':arm,'env_steps':sampler.env_steps,
          'initial_checkpoint_sha256':sha(initial/'checkpoint.pt'),'final_checkpoint_sha256':sha(current/'checkpoint.pt'),
          'final_policy':str(current/'policy.json'),'final_policy_sha256':sha(current/'policy.json'),'updates':updates})


def freeze_training(directory):
    check(directory)
    rows={}
    for seed in SEEDS:
        for arm in ARMS:
            path=directory/'train'/str(seed)/arm/'result.json'; result=read(path)
            if result['status']!='complete' or result['env_steps']!=1024: raise ValueError('Training incomplete')
            policy=Path(result['final_policy'])
            if sha(policy)!=result['final_policy_sha256']: raise ValueError('Final policy changed')
            checkpoint_sha=sha(policy.with_name('checkpoint.pt'))
            if (checkpoint_sha!=result['final_checkpoint_sha256']
                    or checkpoint_sha!=read(policy)['checkpoint_sha256']): raise ValueError('Final checkpoint mismatch')
            rows[f'{seed}/{arm}']={'result_sha256':sha(path),'policy_sha256':sha(policy),
                                  'checkpoint_sha256':sha(policy.with_name('checkpoint.pt'))}
    write(directory/'training_freeze.json',rows)


def evaluate(directory,seed,arm):
    check(directory); frozen=read(directory/'training_freeze.json')
    require_idle_sc2()
    if arm=='rule':
        policy=None; output=directory/'evaluation/rule'; weights={k:0 for k in REWARD_TEMPLATES}
    else:
        task=frozen_task(directory,arm); weights=task['SHAPING']
        resultpath=directory/'train'/str(seed)/arm/'result.json'; result=read(resultpath)
        row=frozen[f'{seed}/{arm}']; policy_path=Path(result['final_policy'])
        if (sha(resultpath)!=row['result_sha256'] or sha(policy_path)!=row['policy_sha256']
                or sha(policy_path.with_name('checkpoint.pt'))!=row['checkpoint_sha256']): raise ValueError('Evaluation freeze mismatch')
        policy=Policy(policy_path); output=directory/'evaluation'/str(seed)/arm
    output.mkdir(parents=True,exist_ok=False)
    m=read(directory/'eval_manifest.json')
    write(output/'run.json',{'seed':seed,'arm':arm,'protocol_sha256':sha(directory/'protocol.json'),
          'manifest_sha256':m['sha256'],'weights':weights,'checkpoint_sha256':policy.checkpoint_sha256 if policy else None,
          'policy_sha256':sha(policy.path) if policy else None,'deterministic':True})
    sampler=Sampler(m,output/'sampling',seed,arm,weights); error=None
    try: sampler.evaluate(policy)
    except BaseException as exc:
        error=f'{type(exc).__name__}: {exc}'; raise
    finally: sampler.close(error)
    result=read(output/'sampling/summary.json')
    if result['completed_episodes']!=16 or result['partial_episodes']: raise ValueError('Incomplete evaluation')
    write(output/'result.json',result)
    print(json.dumps({'evaluation':str(output),'wins':result['wins'],'games':16}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','propose','initialize','train','evaluate','all','freeze-training'])
    parser.add_argument('--study',type=Path,required=True); parser.add_argument('--dimensions',type=Path)
    parser.add_argument('--seed',type=int,choices=SEEDS,default=1701)
    parser.add_argument('--arm',choices=ARMS+['rule'],default='none'); parser.add_argument('--attempt',type=int,default=1)
    args=parser.parse_args(); directory=args.study.resolve()
    if args.command=='prepare': prepare(directory,args.dimensions)
    elif args.command=='propose': propose(directory,args.attempt)
    elif args.command=='initialize': initialize(directory)
    elif args.command=='train': train(directory,args.seed,args.arm)
    elif args.command=='evaluate': evaluate(directory,args.seed,args.arm)
    elif args.command=='freeze-training': freeze_training(directory)
    else:
        initialize(directory)
        for seed in SEEDS:
            for arm in ARMS:
                path=directory/'train'/str(seed)/arm/'result.json'
                if not path.exists(): train(directory,seed,arm)
        if not (directory/'training_freeze.json').exists(): freeze_training(directory)
        for seed,arm in [(1701,'rule')]+[(s,a) for s in SEEDS for a in ARMS]:
            output=directory/'evaluation'/('rule' if arm=='rule' else f'{seed}/{arm}')
            if not (output/'result.json').exists(): evaluate(directory,seed,arm)


if __name__=='__main__': main()
