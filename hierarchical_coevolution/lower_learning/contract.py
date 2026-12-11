"""Shared task, observable role binding, and implemented shaping primitives."""
import math
import numpy as np

SHARED_CONTRACT = {
    'task_id': 'withdraw_cover_8step_v1',
    'roles': {'withdraw': 'Lowest current HP+shield fraction living ally at entry; tie by numeric id.',
              'cover': 'All other living allies; roles fixed throughout this invocation.'},
    'goal': 'Withdraw the vulnerable ally while other allies preserve pressure on the bound visible threat.',
    'target': 'Nearest currently team-visible enemy to withdraw unit at entry; tie by numeric id.',
    'initiation': {'min_living_allies': 2, 'max_min_health_fraction': 0.8,
                   'min_visible_enemies': 1, 'require_any_legal_attack': True,
                   'max_invocations_per_episode': 1},
    'termination': {'max_control_steps': 8, 'on_withdraw_death': True,
                    'on_target_unavailable': True, 'on_true_battle_terminal': True},
    'control': 'All living allies choose native primitive actions; only physical action masks apply.',
    'actor_information': 'Local SMAC observation, own cooldown and previous action, broadcast role/target/protected-ally observations, bound identity onehots and remaining duration.',
    'critic_information': 'Training-only global state plus roles, bound identities and remaining duration.',
    'learning_return': 'Finite-option discounted environment and auxiliary reward only; no unobserved baseline continuation value.',
    'bootstrap': 'Zero at true option end; actual next-state critic at active-option rollout/time-limit truncation; traces stop at boundaries.',
    'evaluation': 'Deterministic final checkpoint inside the same fixed rule controller, full-episode battle wins.',
}
REWARD_TEMPLATES = {
    'withdraw_distance_gain': {
        'description': 'Change of protected-unit distance to bound visible target divided by 2, clipped [-1,1]; zero if either endpoint lacks that visible target. A geometry proxy, not verified threat reduction.',
        'allowed_weights': [0, .01, .025, .05]},
    'cover_target_attack_choice': {
        'description': 'Fraction of currently living cover units submitting a legal attack at the bound target, [0,1]. An action proxy, not proof of firing, damage, or suppression.',
        'allowed_weights': [0, .01, .025, .05]},
    'withdraw_health_loss': {
        'description': 'Negative decrease in protected unit HP+shield fraction across this transition, clipped [-1,0]. Regeneration receives no bonus.',
        'allowed_weights': [0, .01, .025, .05]},
}
MAX_TOTAL_WEIGHT = .1


def hp(unit):
    return (unit['health'] + unit['shield']) / max(1, unit['max_health'] + unit['max_shield'])


def order(name):
    return int(name[1:])


def bind_option(payload):
    state = payload['state']
    living = [name for name, unit in state['allies'].items() if unit['alive']]
    enemies = state['visible_enemies']
    if len(living) < 2 or not enemies:
        return None
    protected = min(living, key=lambda name: (hp(state['allies'][name]), order(name)))
    if hp(state['allies'][protected]) > .8:
        return None
    if not any(any(int(a) >= 6 for a in q['criteria']) for q in payload['questions'].values()):
        return None
    pos = state['allies'][protected]['position']
    target = min(enemies, key=lambda name: (math.dist(pos, enemies[name]['position']), order(name)))
    return {'protected': protected, 'target': target, 'elapsed': 0,
            'roles': {name: ('withdraw' if name == protected else 'cover') for name in living}}


def option_end(option, payload, true_terminal):
    state = payload['state']
    if true_terminal:
        return 'battle_terminal'
    if not state['allies'].get(option['protected'], {}).get('alive', False):
        return 'withdraw_dead'
    if option['target'] not in state['visible_enemies']:
        return 'target_unavailable'
    if option['elapsed'] >= 8:
        return 'horizon'
    return None


def reward_components(before, after, option, actions):
    b, a = before['state'], after['state']
    protected, target = option['protected'], option['target']
    ub, ua = b['allies'][protected], a['allies'][protected]
    distance = 0.0
    if target in b['visible_enemies'] and target in a['visible_enemies'] and ua['alive']:
        db = math.dist(ub['position'], b['visible_enemies'][target]['position'])
        da = math.dist(ua['position'], a['visible_enemies'][target]['position'])
        distance = max(-1.0, min(1.0, (da-db)/2.0))
    covers = [name for name, role in option['roles'].items()
              if role == 'cover' and b['allies'][name]['alive']]
    target_action = 6 + order(target)
    attack = sum(actions[order(name)] == target_action and
                 str(target_action) in before['questions'][name]['criteria'] for name in covers)
    return {'withdraw_distance_gain': distance,
            'cover_target_attack_choice': attack/max(1, len(covers)),
            'withdraw_health_loss': max(-1.0, min(0.0, hp(ua)-hp(ub)))}


def inputs(env, payload, option, previous_actions):
    """Actor never receives env.get_state(); global state is returned separately."""
    n, actions = env.n_agents, env.n_actions
    state = payload['state']
    remaining = (8-option['elapsed'])/8 if option else 0.0
    prot = state['allies'][option['protected']] if option else None
    target = state['visible_enemies'].get(option['target']) if option else None
    prot_ids = [float(option is not None and option['protected'] == f'u{i}') for i in range(n)]
    target_ids = [float(option is not None and option['target'] == f'e{i}') for i in range(env.n_enemies)]
    rows, role_rows = [], []
    for i in range(n):
        name = f'u{i}'
        unit = state['allies'][name]
        role = option['roles'].get(name) if option else None
        role_bits = [float(role == 'withdraw'), float(role == 'cover')]
        role_rows += role_bits
        prev = [float(previous_actions[i] == a) for a in range(actions)]
        own_pos = np.asarray(unit['position'], dtype=np.float32)
        target_rel = ((np.asarray(target['position'])-own_pos)/32).tolist() if target else [0.,0.]
        prot_rel = ((np.asarray(prot['position'])-own_pos)/32).tolist() if prot else [0.,0.]
        cooldown = unit.get('weapon_cooldown_loops') or 0
        extra = role_bits + target_rel + [hp(target) if target else 0., float(target is not None)]
        extra += prot_rel + [hp(prot) if prot else 0., min(1.,max(0.,cooldown/32)), remaining] + prev + prot_ids + target_ids
        rows.append(np.concatenate([np.asarray(env.get_obs_agent(i),dtype=np.float32), extra]))
    critic = np.concatenate([np.asarray(env.get_state(), dtype=np.float32), role_rows, prot_ids, target_ids, [remaining]])
    return np.asarray(rows,dtype=np.float32), np.asarray(critic,dtype=np.float32)
