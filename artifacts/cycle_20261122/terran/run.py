"""Native Terran whole games from the public SMACv2 adapter, one SC2 launch per seed."""
import concurrent.futures as cf
from contextlib import redirect_stderr,redirect_stdout
import gzip, hashlib,json,os,random,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OLD=ROOT/'artifacts/races_20261121/terran'
sys.path.append(str(OLD))
ADAPTER=ROOT/'SMAC_skills/sc2_skill_adapter'
sys.path.insert(0,str(ADAPTER))
os.environ.update(SC2PATH=str(ROOT/'StarCraftII'),TMPDIR=str(HERE/'tmp'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
from bridge.config import load_config,public_brief,digest
from bridge.scenarios import generate_manifest,validate_manifest
from bridge.environment import ReplayableEnv,audit_unit_balance
from bridge.runner import initial_state_digest,outcome
from bridge.policy import build_request
from bridge.feedback import action_feedback
from bridge.skill_runtime import manager_configuration,load_manager
from argparse import Namespace

PANELS={'D':(271100000,96),'V':(271101000,96),'X':(271102000,96),**{f'A{k+1}':(271200000+k*1000,100) for k in range(3)},**{f'B{k+1}':(271210000+k*1000,100) for k in range(3)}}
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):
    temp=p.with_suffix('.pending')
    temp.write_text(json.dumps(d,ensure_ascii=False,separators=(',',':')));temp.replace(p)
def prepare():
    cfg=load_config(5,'terran');cfg['unit_balance']='native'
    for name,(seed,n) in PANELS.items():
        path=HERE/'panels'/f'{name}.json'
        if not path.exists():
            m=generate_manifest(cfg,n,seed);validate_manifest(m);write(path,m)
    paths=[*sorted((ADAPTER/'bridge').glob('*.py')),*sorted((ROOT/'SMAC_skills/skills/current').rglob('*.py'))]
    lock=dict(env=cfg,primary='Full-game paired strict >90%. Each decision uses only team-visible state. Fixed champion vs new frozen candidate on three independent 100-game seed blocks, Wilson and paired exact differences. Prior and current formal results are excluded from fitting.',panels={n:sha(HERE/'panels'/f'{n}.json') for n in PANELS},sources={str(p.relative_to(ROOT)):sha(p) for p in paths})
    if not (HERE/'protocol.json').exists():write(HERE/'protocol.json',lock)
def arm_lock(name):
    import ast
    files=[HERE/'run.py'];todo=[name];seen=set()
    while todo:
        item=todo.pop()
        if item in seen:continue
        seen.add(item)
        f=HERE/(item+'.py')
        if not f.exists(): f=OLD/(item+'.py')
        if not f.exists():continue
        files.append(f);tree=ast.parse(f.read_text())
        for node in ast.walk(tree):
            if isinstance(node,ast.ImportFrom):todo.append(node.module or '')
            if isinstance(node,ast.Import):todo.extend(a.name for a in node.names)
    for m in ['tracker_model.json','champ_model.json']:
        files.append(OLD/m)
    # The champion resolves leaf modules dynamically from its frozen tree.
    baseline=read(OLD/'H3_lock.json')['sources']
    files.extend(OLD/x for x in baseline)
    if name.startswith('enroll'):
        extra=read(HERE/(name+'.json'))
        files+=[HERE/(name+'.json'),*[HERE/k for k in extra.get('include',[])]]
    source={str(p.relative_to(ROOT)):sha(p) for p in files}
    dest=HERE/'locks'/f'{name}.json'
    if not dest.exists():write(dest,source)
    assert read(dest)==source,name
def run(job):
    split,arm,idx=job
    from absl import flags
    import numpy as np
    if not flags.FLAGS.is_parsed():flags.FLAGS(['terran5'])
    m=read(HERE/'panels'/f'{split}.json');e=m['episodes'][idx-1];seed=e['sc2_seed']
    folder=HERE/'games'/split/arm/f'{idx:03}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():return
    cfg=dict(m['env_args'],seed=seed,replay_dir=str(folder))
    random.seed(seed);np.random.seed(seed)
    params=manager_configuration(Namespace(race_profile='terran'));man=load_manager('current')(**params['manager_kwargs']);man.reset()
    from importlib import import_module
    expert=import_module(arm).TeamPolicy() if arm!='base' else None
    env=ReplayableEnv(cfg)
    try:
        env.reset_record(e);env.env.scenario_brief=public_brief(cfg);data=env._controller.data()
        initial=initial_state_digest(env);audit=audit_unit_balance(env,data);health={};shields={};prev={};feedback=None
        rows=[];done=False;errors=0
        while not done:
            payload=build_request(env,data,'offline',0,health,prev,shields,feedback);s=payload['state'];s.pop('episode',None)
            if not man.active:man.select('adaptive_focus_fire',posture='balanced')
            acts,tele=man.step(payload,env.n_agents)
            if expert:
                acts,mode=expert.act(s,acts.copy())
            else:mode='baseline'
            masks=env.get_avail_actions()
            assert len(acts)==5 and all(type(x)==int and v[x] for x,v in zip(acts,masks)),(acts,masks)
            man.commit_final_actions(acts)
            def compact(units,own):
                return {k:[u['unit_type_id'],u['position'],u['health'],u.get('weapon_cooldown_loops') if own else None] for k,u in units.items() if u['alive']}
            rows.append({'step':len(rows)+1,'allies':compact(s['allies'],True),'enemies':compact(s['visible_enemies'],False),'masks':masks,'actions':acts,'mode':mode})
            health={u.tag:u.health for u in env.agents.values()};shields={u.tag:u.shield for u in env.agents.values()};prev={f'u{i}':str(v) for i,v in enumerate(acts)}
            loop=env._obs.observation.game_loop
            reward,done,info=env.step(acts);feedback=action_feedback(env,loop)
            errors+=len(feedback['unmatched_observation_errors'])+sum(len(x['observation_errors']) for x in feedback['actors'].values())
        replay=folder/'episode.SC2Replay';replay.write_bytes(env._controller.save_replay())
        tr=folder/'trace.json.gz'
        with gzip.open(tr,'wt') as f:json.dump(rows,f,separators=(',',':'))
        write(folder/'result.json',dict(arm=arm,seed=seed,scenario=e['sha256'],initial=initial,steps=len(rows),outcome=outcome(info,env),info=info,errors=errors,version=env._controller.ping().game_version,roster=audit['profiles'] if 'profiles' in audit else audit,replay_sha=sha(replay),trace_sha=sha(tr),source=read(HERE/'locks'/f'{arm}.json')))
    finally:env.close()
def retry(job):
    for i in range(3):
        try:return run(job)
        except Exception as e:
            if i==2 or not any(w in str(e).lower() for w in ('port','socket','exited','connection','timeout')):raise
def batch(split,arms,start,end,workers):
    for a in arms.split(','):arm_lock(a)
    jobs=[(split,a,i) for i in range(int(start),int(end)+1) for a in arms.split(',')]
    with cf.ProcessPoolExecutor(int(workers)) as pool:
        for x in pool.map(retry,jobs):pass
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    else:batch(*sys.argv[1:])
