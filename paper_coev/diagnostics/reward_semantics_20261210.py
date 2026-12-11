"""Check exact upstream attack-mask and production reward-metric semantics on CPU."""
import ast
import math
from types import SimpleNamespace as NS
import numpy as np
from paper_coev.diagnostics.lower_learning_20261210 import ROOT, OUT, sha
from paper_coev.protocol import save_json
from paper_coev.vec_env import extract_public_step_info, get_obs_layout


def main():
    path=ROOT/'baselines/repos/smacv2/smacv2/env/starcraft2/starcraft2.py'
    cls=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='StarCraft2Env')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='get_avail_agent_actions')
    scope={'Direction':NS(NORTH=0,SOUTH=1,EAST=2,WEST=3)}
    exec(compile(ast.Module(body=[method],type_ignores=[]),str(path),'exec'),scope)
    actor=NS(health=80,weapon_cooldown=0.,unit_type=74,pos=NS(x=10.,y=10.))
    enemy=NS(health=80,unit_type=73,pos=NS(x=13.,y=10.))
    env=NS(n_actions=7,n_actions_no_attack=6,conic_fov=False,map_type='protoss_gen',action_mask=True,
           enemies={0:enemy},get_unit_by_id=lambda i:actor,can_move=lambda u,d:True,
           unit_shoot_range=lambda i:6.,distance=lambda x,y,xx,yy:math.hypot(x-xx,y-yy))
    ready=scope['get_avail_agent_actions'](env,0)
    actor.weapon_cooldown=32.
    cooling=scope['get_avail_agent_actions'](env,0)
    assert ready==cooling and ready[6]==1
    obs=np.zeros((5,92),np.float32)
    own=get_obs_layout('protoss',5)['own_start']
    obs[:,own:own+2]=1.
    obs[:,own+2:own+4]=.5
    obs[:,own+4]=1.
    avail=np.ones((5,11),np.float32);avail[:,0]=0.
    metrics={}
    for action,name in [(1,'stop'),(2,'move'),(6,'attack_order')]:
        info=extract_public_step_info(obs,avail,'protoss',np.full(5,action))
        metrics[name]={k:info[k] for k in ['move_frac','attack_frac','wasted_move_when_shootable']}
    assert metrics['stop']['move_frac']==0. and metrics['stop']['wasted_move_when_shootable']==1.
    result=dict(source_sha256=sha(path),ready_mask=ready,cooldown32_mask=cooling,
                attack_mask_does_not_test_weapon_ready=True,metric_examples=metrics,
                conclusion='Metric counts non-attack commands when a target is legally attackable, including Stop. It is not measured missed firing opportunities or damage. Post-transition avail is used by EpisodeTracker.',
                scope='Exact production methods on CPU fixtures; not a measured win-rate effect; Round 0 reward_expr is None')
    save_json(OUT/'reward_semantics_audit.json',result)
    print(result)


if __name__=='__main__':
    main()
