"""Read-only source and old-result audit, with an upstream observation regression fixture."""
import ast
import hashlib
import json
import logging
import math
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from paper_coev.config import ROOT
from paper_coev.protocol import paired_stats, save_json

OUT = ROOT/'paper_coev/runs/lower_learning_diagnostic_20261210'


def observation_fixture(path):
    """Execute the exact upstream method, without constructing/launching SC2."""
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'StarCraft2Env')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'get_obs_agent')
    scope = {'np':np, 'logging':logging}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), scope)
    def unit(x, y):
        return NS(health=80., health_max=80., shield=80., pos=NS(x=x,y=y), unit_type=74)
    env = NS(n_agents=2, n_actions_move=4, n_actions_no_attack=6, obs_starcraft=True,
             conic_fov=False, obs_pathing_grid=False, obs_terrain_height=False,
             obs_all_health=True, shield_bits_enemy=1, shield_bits_ally=1,
             mask_enemies=False, unit_type_bits=3, obs_own_health=True, obs_own_pos=True,
             stochastic_health=False, stochastic_attack=False, replace_teammates=False,
             obs_last_action=False, obs_timestep_number=False, debug=False,
             map_x=32., map_y=32., prob_obs_enemy=1., enemy_tags=[None,None],
             obs_enemies=np.zeros((2,2)), enemies={0:unit(11,10), 1:unit(31,31)})
    allies = [unit(10,10), unit(10,11)]
    env.get_unit_by_id = lambda i: allies[i]
    env.get_obs_move_feats_size = lambda:4
    env.get_obs_enemy_feats_size = lambda:(2,9)
    env.get_obs_ally_feats_size = lambda:(1,9)
    env.get_obs_own_feats_size = lambda:7
    env.unit_sight_range = lambda i:9.
    env.get_avail_agent_actions = lambda i:np.array([0,1,1,1,1,1,1,0])
    env.get_true_avail_agent_actions = env.get_avail_agent_actions
    env.distance = lambda x,y,xx,yy: math.hypot(x-xx, y-yy)
    env.unit_max_shield = lambda u:80.
    env.get_unit_type_id = lambda u,ally:0
    obs = scope['get_obs_agent'](env, 0)
    rows = obs[4:22].reshape(2,9)
    return dict(near_enemy_in_sight=True, near_enemy_attack_available=True,
                near_enemy_observation_nonzero=bool(np.any(rows[0])),
                enemy_observation_rows=rows.tolist(), source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    official = ROOT/'baselines/repos/smacv2/smacv2/env/starcraft2/starcraft2.py'
    old = ROOT/'smacv2/smacv2/env/starcraft2/starcraft2.py'
    current_fixture, patched_fixture = observation_fixture(official), observation_fixture(old)
    assert not current_fixture['near_enemy_observation_nonzero']
    assert patched_fixture['near_enemy_observation_nonzero']
    src = ROOT/'paper_coev/runs/v2_protoss_400k_s101'
    panels = {}
    for panel in ['dev_200','test_in_dist_200']:
        names = ['llm_only','llm_prior_bc','r0_p0_k0']
        results = {n:json.loads((src/'evals'/f'{panel}__{n}.json').read_text()) for n in names}
        pairs = {f'{a}__{b}':paired_stats(results[a],results[b]) for i,a in enumerate(names) for b in names[i+1:]}
        panels[panel] = dict(results={k:{field:r[field] for field in ['n','wins','win_rate','by_regime','by_melee']} for k,r in results.items()},
            pairs=pairs, fixed_whole_episode_oracle_union=sum(any(row) for row in zip(*(results[n]['outcomes'] for n in names))))
    old_manifest = json.loads((ROOT/'artifacts/protoss95_glm_20261125/trials/manifests/nat1.json').read_text())
    bc_log = json.loads((src/'shared_llm_prior_bc/bc_log.json').read_text())
    state = json.loads((src/'coev_state.json').read_text())
    result = dict(observation_regression=dict(official=current_fixture, historical_patched=patched_fixture),
                  old_env_args=old_manifest['env_args'], l15_results=panels,
                  bc_log=bc_log, qd_round0=state['qd_round0'],
                  teacher_interface_differences=['shared allied team vision vs per-agent local obs',
                      'own weapon cooldown and active orders absent from official actor obs',
                      'native unit IDs and automatic acquisition vs official custom allied units'],
                  source_edits=0)
    save_json(OUT/'source_audit.json', result)
    print(json.dumps(dict(official_fixture=current_fixture, historical_fixture=patched_fixture,
                          old_unit_balance=old_manifest['env_args']['unit_balance'],
                          oracle_unions={k:v['fixed_whole_episode_oracle_union'] for k,v in panels.items()},
                          qd=state['qd_round0']), indent=2))


if __name__ == '__main__':
    main()
