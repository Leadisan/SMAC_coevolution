"""Native Terran whole games from the public SMACv2 adapter, one SC2 launch per seed."""
import concurrent.futures as cf
from contextlib import redirect_stderr,redirect_stdout
import gzip, hashlib,json,os,random,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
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

PANELS={'D1':(260100000,48),'D2':(260110000,64),'D3':(260120000,96),'H1':(260200000,300),'H2':(260210000,300),'H3':(260220000,300)}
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
    lock=dict(env=cfg,primary='Complete wins including timeout/draw in denominator. Fixed same native configurations. Strict point win rate >.85; Wilson interval shown. Development screening D1, validation D2/D3, each successive confirmation independently frozen. Baseline current adaptive-skill plus terran race profile, balanced posture. No KeepHealOrder or extra actions.',panels={n:sha(HERE/'panels'/f'{n}.json') for n in PANELS},sources={str(p.relative_to(ROOT)):sha(p) for p in paths})
    if not (HERE/'protocol.json').exists():write(HERE/'protocol.json',lock)
def arm_lock(name):
    code=HERE/(name+'.py') if name not in ('base',) else None
    source={p.name:sha(p) for p in [HERE/'run.py',*([code] if code else [])]}
    if code and name not in ['policy1']:
        for p in ('policy1.py','policy2.py','policy3.py'):
            if (HERE/p).exists() and (('import '+p[:-3]) in code.read_text() or ('from '+p[:-3]+' import') in code.read_text()):source[p]=sha(HERE/p)
    path=HERE/'locks'/f'{name}.json'
    if not path.exists():write(path,source)
    assert read(path)==source,(name,source,read(path))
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
