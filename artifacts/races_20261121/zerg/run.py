"""Native Zerg battles, compiled policies observe bridge public payloads only."""
import os, sys, json, gzip, hashlib, random, copy, time, traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ADAPTER=ROOT/'SMAC_skills/sc2_skill_adapter'
sys.path[:0]=[str(ADAPTER),str(ROOT/'SMAC_skills/skills')]
os.environ.update(SC2PATH=str(ROOT/'StarCraftII'),TMPDIR=str(HERE/'tmp'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
from bridge.config import load_config,public_brief
from bridge.scenarios import generate_manifest,validate_manifest
from bridge.environment import ReplayableEnv,audit_unit_balance
from bridge.policy import build_request
from bridge.feedback import action_feedback
from bridge.runner import initial_state_digest,outcome
from current.skill_manager import SkillManager
from absl import flags
def read(p):return json.loads(p.read_text())
def put(p,v):
    p.parent.mkdir(parents=True,exist_ok=True); q=p.with_suffix('.tmp');q.write_text(json.dumps(v,ensure_ascii=False,separators=(',',':')));q.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def manifest(split):return HERE/(split+'.json')
def gpath(split,arm,i):return HERE/'games'/split/arm/f'{i:03d}'
def setup():
    cfg=load_config(5,'zerg');cfg['unit_balance']='native'
    for name,n,seed in [('dev',96,260200000),('refine',96,260201000),('test',300,260202000),('testB',300,260203000),('devB',128,260204000),('testC',300,260205000)]:
        m=generate_manifest(cfg,n,seed);validate_manifest(m)
        if manifest(name).exists():assert m==read(manifest(name))
        else:put(manifest(name),m)
    put(HERE/'protocol.json',dict(map='zerg_5_vs_5',unit_balance='native',primary='win/total including all draws/timeout; target strictly >85 percent on 300 fresh paired games',baseline='skills/current SkillManager(race_profile=zerg) adaptive_focus_fire balanced, horizon 4, no extra switches',learning='Develop on dev and refine and additional distinct devB; independent panels sealed before fit. Only previous development replay features are sent to GLM. Track natural small-group and lone survivor opportunities.'))
def native(job):
    split,arm,i=job;p=gpath(split,arm,i)
    if (p/'result.json').exists():return
    from policy import make_policy
    if not flags.FLAGS.is_parsed():flags.FLAGS(['native'])
    m=read(manifest(split));ep=m['episodes'][i];seed=ep['sc2_seed'];cfg=copy.deepcopy(m['env_args'])
    cfg.update(seed=seed,replay_dir=str(p));p.mkdir(parents=True,exist_ok=True)
    random.seed(seed)
    import numpy as np
    np.random.seed(seed)
    env=ReplayableEnv(cfg)
    try:
        env.reset_record(ep);env.env.scenario_brief=public_brief(cfg);data=env._controller.data()
        audit=audit_unit_balance(env,data);assert audit['passed']
        initial=initial_state_digest(env);manager=SkillManager(race_profile='zerg');controller=make_policy(arm)
        hp={};sh={};old={};feedback=None;rows=[];step=0
        while True:
            payload=build_request(env,data,'local',0,hp,old,sh,feedback)
            state=payload['state'];loop=state['game_loop']; acts=None
            if controller.needs_base:
                if not manager.active:manager.select('adaptive_focus_fire',posture='balanced')
                acts,_=manager.step(payload,5)
            actions,mode=controller.act(state,acts)
            masks=env.get_avail_actions()
            assert len(actions)==5 and all(m[a] for m,a in zip(masks,actions)),(actions,masks)
            if controller.needs_base:manager.commit_final_actions(actions)
            slim=lambda u:[u['unit_type_id'],u['position'],u['health'],u.get('weapon_cooldown_loops')]
            allies={k:slim(v) for k,v in state['allies'].items() if v['alive']}
            enemies={k:slim(v) for k,v in state['visible_enemies'].items()}
            hp={u.tag:u.health for u in env.agents.values()}; sh={u.tag:u.shield for u in env.agents.values()};old={f'u{i}':str(a) for i,a in enumerate(actions)}
            _,done,info=env.step(actions);feedback=action_feedback(env,loop)
            assert env._obs.observation.game_loop-loop==8
            rows.append([step,allies,enemies,actions,mode])
            step+=1
            if done:break
        # Terminal full state for retrospective measurements only.
        terminal=[[u.unit_type,u.health] for u in env.agents.values()];eterminal=[[u.unit_type,u.health] for u in env.enemies.values()]
        replay=p/'episode.SC2Replay';replay.write_bytes(env._controller.save_replay())
        trace=p/'trace.gz'
        with gzip.open(trace,'wt',compresslevel=2) as f:json.dump(rows,f,separators=(',',':'))
        put(p/'result.json',dict(seed=seed,scenario=ep['sha256'],initial=initial,arm=arm,outcome=outcome(info,env),steps=step,terminal=terminal,enemy_terminal=eterminal,trace=sha(trace),replay=sha(replay)))
    finally:env.close()
def run(job):
    for t in range(4):
        try:return native(job)
        except Exception as e:
            retry=any(w in str(e).lower() for w in ('timeout','timed out','socket','connection','sc2 instance already exited','port','failed to connect'))
            if not retry or t==3:raise
def batch(split,arms,begin,end,workers):
    jobs=[(split,a,i) for i in range(int(begin),int(end)) for a in arms.split(',')]
    with ProcessPoolExecutor(int(workers)) as pool:
        for _ in pool.map(run,jobs):pass
if __name__=='__main__':
    if sys.argv[1]=='prepare':setup()
    else:batch(*sys.argv[2:])
