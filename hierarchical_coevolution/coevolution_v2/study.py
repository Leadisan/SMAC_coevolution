"""Frozen pilot and first 50k-step candidate screening. No automatic skill promotion."""
import argparse,fcntl,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'SMAC_skills/sc2_skill_adapter')]
from hierarchical_coevolution.study import read,write,sha,execution_sources
from bridge.config import load_config
from bridge.scenarios import generate_manifest,validate_manifest
from .sampler import Sampler
from .recurrent import Policy
PYTHON=ROOT/'.venv-coevolution/bin/python'
SEEDS=[1801,1802,1803]


def sources():
    return dict(execution_sources(),**{str(p.relative_to(ROOT)):sha(p) for folder in ('coevolution_v2','lower_learning') for p in (ROOT/'hierarchical_coevolution'/folder).glob('*.py')})

def prepare(d,kind):
    if d.exists():raise FileExistsError(d)
    hist_h,hist_s=set(),set()
    for p in (ROOT/'artifacts').rglob('*.json'):
        if 'manifest' not in p.name and p.name not in ('smoke.json','development.json','confirmation.json','holdout.json','fresh.json','screen.json','regression.json','acceptance.json','replication.json'):continue
        v=read(p)
        if isinstance(v,dict) and 'env_args' in v and 'episodes' in v:
            validate_manifest(v);hist_h.update(e['sha256'] for e in v['episodes']);hist_s.update(e['sc2_seed'] for e in v['episodes'])
    config=load_config(5,'protoss');config['unit_balance']='native'
    steps=512 if kind=='smoke' else 50000;count=128 if kind=='smoke' else 3000;base=610000 if kind=='smoke' else 710000
    manifests={}
    for i,s in enumerate(SEEDS):manifests[f'train_manifest_{s}']=generate_manifest(config,count,base+i*10000)
    manifests['dev_manifest']=generate_manifest(config,4 if kind=='smoke' else 32,base+40000)
    # Test split is sealed and not executed by screening. 300 unique independent scenarios.
    manifests['test_manifest']=generate_manifest(config,300,base+50000)
    for m in manifests.values():
        hs={e['sha256'] for e in m['episodes']};ss={e['sc2_seed'] for e in m['episodes']}
        if hs&hist_h or ss&hist_s or len(hs)!=len(m['episodes']):raise ValueError('Historical/split overlap')
        hist_h.update(hs);hist_s.update(ss)
    protocol={'kind':kind,'stage':'recurrent_lower_screening_and_local_8b_preflight','seeds':SEEDS,'env_steps_per_candidate_seed':steps,'batch_env_steps':256 if kind=='smoke' else 1024,
        'target_design':{'rounds':4,'candidates_per_round':3,'trial_steps':50000,'admitted_extension_steps':200000,'arms':['full','fixed_upper','ordinary_alternating'],'final_games_per_checkpoint':300,'tree_depth':4},
        'implemented_scope':'First-round recurrent lower screening; upper two-mode generation and gated preference training. Full four-round comparative driver not yet implemented.',
        'return_scope':'Finite 8-step option; rule prefix/suffix count in total budget, no suffix reward credit.',
        'architecture':'Shared GRU actor with legal role/target messages and 3-way goal code; centralized feed-forward critic; minimal independent R-MAPPO-style PPO.',
        'candidate_definition':'3 LLM-proposed shaping mixtures in a fixed withdraw/cover option; goal code conditions shared architecture. Not novel skill discovery.',
        'recurrent_reset':'Option entry, episode entry, death, and training rollout boundary (logged); evaluation has no artificial batch resets.',
        'baseline':'Same recurrent initialization, goal code and step budget; zero auxiliary reward, separately matched per candidate.',
        'information':'Local obs plus legal team target/role message; hidden state only in training critic.',
        'boundary_labels':'Observable local separation gain >=1 and health loss <=.1 = complete; protected death = abort; missing target = unknown; horizon is never automatic success.',
        'tree_use':'Fit diagnostic depth-4 trees after screening; no unvalidated tree deployment.',
        'selection':'Development only; final 300-scenario test remains sealed. No automatic incumbent replacement.',
        'execution_source_hashes':sources(),'manifests':{k:v['sha256'] for k,v in manifests.items()},'automatic_promotion':False}
    write(d/'protocol.json',protocol)
    for k,v in manifests.items():write(d/(k+'.json'),v)
    for name in protocol['execution_source_hashes']:
        if name.endswith('.py'):
            p=d/'source_snapshot'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((ROOT/name).read_bytes())
    print(json.dumps({'prepared':str(d),'kind':kind,'steps_per_run':steps}),flush=True)


def check(d):
    p=read(d/'protocol.json');assert p['execution_source_hashes']==sources(),'Frozen sources changed'
    for k,h in p['manifests'].items():
        m=read(d/(k+'.json'));validate_manifest(m);assert m['sha256']==h
    return p


def learn(seed,out,initial=None,rollout=None):
    cmd=[str(PYTHON),'-m','hierarchical_coevolution.coevolution_v2.learner','--seed',str(seed),'--out',str(out)]
    if initial:cmd+=['--initial',str(initial)]
    if rollout:cmd+=['--rollout',str(rollout)]
    subprocess.run(cmd,cwd=ROOT,check=True)


def run(d,candidates):
    p=check(d)
    # One owner only, and never interrupt existing SC2 processes.
    lock=(ROOT/'artifacts/coevolution_v2.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if subprocess.run(['pgrep','-x','SC2_x64'],stdout=subprocess.DEVNULL).returncode==0:raise RuntimeError('SC2 busy')
    specs=read(candidates);assert len(specs)==3
    keys={'withdraw_distance_gain','cover_target_attack_choice','withdraw_health_loss'}
    for q in specs:
        assert set(q['weights'])==keys and all(v in (0,.01,.025,.05) for v in q['weights'].values()) and sum(q['weights'].values())<=.1+1e-9
    freeze={'specs':specs,'candidate_source':str(candidates),'candidate_sha256':sha(candidates),'protocol_sha256':sha(d/'protocol.json')}
    if (d/'candidate_freeze.json').exists():assert read(d/'candidate_freeze.json')==freeze
    else:write(d/'candidate_freeze.json',freeze)
    results=[]
    for seed in SEEDS:
        initial=d/'initial'/str(seed)
        if not initial.exists():learn(seed,initial)
        # Each goal has its own exactly matched no-shaping control.
        for goal,spec in enumerate(specs):
            for arm in ('none','candidate'):
                dest=d/'train'/str(seed)/f'g{goal}_{arm}'
                if (dest/'result.json').exists():results.append(read(dest/'result.json'));continue
                if dest.exists():raise RuntimeError(f'Partial run requires audit before resume: {dest}')
                dest.mkdir(parents=True);weights=spec['weights'] if arm=='candidate' else dict.fromkeys(keys,0.)
                sampler=Sampler(read(d/f'train_manifest_{seed}.json'),dest/'sampling',seed,arm,weights)
                current=initial;err=None;updates=[];policy=None
                try:
                    remaining=p['env_steps_per_candidate_seed'];batch=0
                    while remaining:
                        count=min(remaining,p['batch_env_steps']);new=Policy(current/'policy.json',goal)
                        # Explicit hidden reset at each training rollout boundary, including partial options.
                        sampler.emit('recurrent_rollout_reset',env_steps=sampler.env_steps,policy_version=new.version)
                        policy=new
                        rollout=sampler.collect(policy,count)
                        b=dest/f'batch_{batch}';write(b/'rollout.json',rollout)
                        learn(seed,b/'update',current/'checkpoint.pt',b/'rollout.json');current=b/'update'
                        updates.append(read(current/'update.json'));remaining-=count;batch+=1
                        print(json.dumps({'seed':seed,'goal':goal,'arm':arm,'steps':sampler.env_steps,'active':len(rollout['transitions'])}),flush=True)
                except BaseException as e:err=repr(e);raise
                finally:sampler.close(err)
                result={'status':'complete','seed':seed,'goal':goal,'arm':arm,'env_steps':sampler.env_steps,'policy':str(current/'policy.json'),'policy_sha256':sha(current/'policy.json'),'initial_checkpoint_sha256':sha(initial/'checkpoint.pt'),'updates':updates}
                write(dest/'result.json',result);results.append(result)
    write(d/'training_complete.json',{'status':'complete','runs':results,'env_steps':sum(x['env_steps'] for x in results)})
    # Development evaluation is diagnostic, never the final test.
    evals=[]
    for r in [None]+results:
        label='rule' if r is None else f"{r['seed']}_g{r['goal']}_{r['arm']}"
        out=d/'development'/label
        if out.exists():raise FileExistsError(out)
        policy=None if r is None else Policy(r['policy'],r['goal'])
        sampler=Sampler(read(d/'dev_manifest.json'),out,0,label,dict.fromkeys(keys,0.));err=None
        try:sampler.evaluate(policy)
        except BaseException as e:err=repr(e);raise
        finally:sampler.close(err)
        evals.append({'label':label,**read(out/'summary.json')})
        print(json.dumps(evals[-1]),flush=True)
    # Assert paired native initial state identity for every arm.
    reference=[e['initial_state_sha256'] for e in read(d/'development/rule/episodes.json')]
    for r in evals:assert [e['initial_state_sha256'] for e in read(d/'development'/r['label']/'episodes.json')]==reference
    write(d/'result.json',{'status':'complete','training_runs':len(results),'training_env_steps':sum(x['env_steps'] for x in results),'development':evals,'paired_initial_states':True,'test_games':0,'promoted':False})

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('command',choices=['prepare','run']);a.add_argument('--study',type=Path,required=True);a.add_argument('--kind',choices=['smoke','screen'],default='smoke');a.add_argument('--candidates',type=Path);v=a.parse_args()
    if v.command=='prepare':prepare(v.study,v.kind)
    else:run(v.study,v.candidates)
