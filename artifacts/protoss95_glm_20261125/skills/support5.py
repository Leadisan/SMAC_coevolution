"""Team-support rules on top of the frozen deployment (fifth revision: covered dodge on reload).

answer:   an enemy that can strike an ally while no ally can strike it back is approached
          by the nearest teammate that has nothing in reach and is within one step of it.
stepback: an ally that is struck only by such unanswered enemies, cannot strike back itself,
          and has no teammate within 4, steps to a square no visible enemy can reach if one exists.
Usage as an arm: variant = "answer=on|stepback=off|gap=2.3|only_idle=on".
The inner policy is the exact incumbent (muster3 with empty parameters).
"""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import opening_config
import muster3

RANGE = {73: .1, 74: 6., 4: 7.}
RADIUS = {73: .5, 74: .625, 4: 1.}


def idx(k):
    return int(k[1:])


def reach(u, v):
    return RANGE[u['unit_type_id']] + u['radius'] + v['radius']


def parse(variant):
    cfg = dict(answer=False, stepback=False, gap=2.3, only_idle=True,
               hold=False, hold_muster=False, ready=4.0, margin=0.1, dodge=False, keep=False, press=2.5)
    for item in variant.split('|'):
        if item:
            key, value = item.split('=')
            cfg[key] = value == 'on' if value in ('on', 'off') else float(value)
    return cfg


class TeamPolicy:
    def __init__(self, variant):
        self.cfg = parse(variant)
        self.variant = variant
        self.inner = muster3.TeamPolicy('')
        self.telemetry = {}

    def support(self, s, cmd, muster=False):
        cfg = self.cfg
        live = {k: u for k, u in s['allies'].items() if u['alive']}
        foes = s['visible_enemies']
        info = dict(unanswered=0, stepped=[], backed=[], held=[], band=0, dodged=[])
        rel = s['relations']
        if not foes:
            return cmd, info
        for a, u in live.items():
            if u['unit_type_id'] != 73 and any(reach(u, v) - cfg['margin'] >= math.dist(u['position'], v['position']) for v in foes.values()) \
                    and not any(rel[a][e]['smac_attack_available'] for e in foes):
                info['band'] += 1
        if cfg['hold']:
            # Native weapon reach exceeds the mask's command range (6 for Stalkers, 7 for Colossus).
            # A stopped unit acquires and fires at enemies inside native reach by itself.
            for a, u in live.items():
                i = idx(a)
                if u['unit_type_id'] == 73 or cmd[i] >= 6 or u['weapon_cooldown_loops'] is None or u['weapon_cooldown_loops'] > cfg['ready']:
                    continue
                if any(rel[a][e]['smac_attack_available'] for e in foes):
                    continue
                if any(reach(u, v) - cfg['margin'] >= math.dist(u['position'], v['position']) for v in foes.values()):
                    cmd[i] = 1
                    info['held'].append(a)
        if cfg['dodge'] and not muster:
            # A Stalker on reload with an enemy Zealot pressed against it steps away only when a ready
            # teammate can legally strike that Zealot: the dodge never costs a shot of its own.
            for a, u in live.items():
                if u['unit_type_id'] != 74 or u['weapon_cooldown_loops'] is None or u['weapon_cooldown_loops'] <= 8:
                    continue
                pressed = [e for e, v in foes.items() if v['unit_type_id'] == 73 and math.dist(u['position'], v['position']) <= cfg['press']]
                if not pressed:
                    continue
                if not any(b != a and w['unit_type_id'] == 74 and w['weapon_cooldown_loops'] <= 4 and
                           any(rel[b][e]['smac_attack_available'] for e in pressed) for b, w in live.items()):
                    continue
                order = cmd[idx(a)]
                target = foes.get('e' + str(order - 6)) if order >= 6 else None
                best = None
                for j, m in s['movement_candidates'][a].items():
                    p = m['destination']
                    if any(math.dist(p, w['position']) < RADIUS[u['unit_type_id']] + RADIUS[w['unit_type_id']] + .1 for b, w in live.items() if b != a):
                        continue
                    if cfg['keep'] and target is not None and math.dist(p, target['position']) > RANGE[74] + u['radius'] + target['radius'] - .1:
                        continue
                    gain = min(math.dist(p, foes[e]['position']) for e in pressed)
                    if best is None or gain > best[0]:
                        best = (gain, int(j))
                if best is None or best[0] <= math.dist(u['position'], foes[pressed[0]]['position']) + .1:
                    continue
                cmd[idx(a)] = best[1]
                info['dodged'].append(a)
        if len(live) < 2:
            return cmd, info
        struck = {k: [e for e in foes if rel[k][e]['in_enemy_weapon_range']] for k in live}
        can_hit = {k: [e for e in foes if rel[k][e]['in_weapon_range']] for k in live}
        unanswered = {e for k, es in struck.items() for e in es if not any(e in can_hit[a] for a in live)}
        info['unanswered'] = len(unanswered)
        if cfg['answer'] and unanswered and not muster:
            for a, u in live.items():
                if can_hit[a]:
                    continue
                i = idx(a)
                here = u['position']
                gap, e = min((math.dist(here, foes[e]['position']) - reach(u, foes[e]), e) for e in unanswered)
                if not 0 < gap <= cfg['gap']:
                    continue
                if not cfg['only_idle'] and cmd[i] >= 6:
                    current = 'e' + str(cmd[i] - 6)
                    if current not in foes or math.dist(here, foes[current]['position']) <= math.dist(here, foes[e]['position']) + .5:
                        continue
                elif cfg['only_idle'] and cmd[i] >= 6:
                    continue
                options = [(math.dist(m['destination'], foes[e]['position']), int(j)) for j, m in s['movement_candidates'][a].items()]
                if options and min(options)[0] < math.dist(here, foes[e]['position']) - .1:
                    cmd[i] = min(options)[1]
                    info['stepped'].append(a)
        if cfg['stepback']:
            for k, u in live.items():
                if not struck[k] or can_hit[k] or any(e not in unanswered for e in struck[k]):
                    continue
                if any(math.dist(u['position'], w['position']) <= 4 for m, w in live.items() if m != k):
                    continue
                i = idx(k)
                safe = [(min(math.dist(m['destination'], v['position']) - reach(v, u) for v in foes.values()), int(j))
                        for j, m in s['movement_candidates'][k].items()]
                if safe and max(safe)[0] > 0 and max(safe)[0] > min(math.dist(u['position'], v['position']) - reach(v, u) for v in foes.values()):
                    cmd[i] = max(safe)[1]
                    info['backed'].append(k)
        return cmd, info

    def act(self, payload, base_actions):
        orders = self.inner.act(payload, base_actions)
        info = dict(unanswered=0, stepped=[], backed=[], held=[], band=0)
        phase = opening_config.STATE.get('phase', 'combat')
        in_muster = phase == 'muster' and opening_config.STATE.get('controller') == 'muster_contact'
        if phase == 'combat' or (self.cfg['hold'] and self.cfg['hold_muster']):
            orders, info = self.support(payload['state'], list(orders), muster=in_muster)
        self.telemetry = dict(self.inner.telemetry, support=info)
        return orders
