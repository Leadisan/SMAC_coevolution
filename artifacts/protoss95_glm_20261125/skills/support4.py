"""Team-support rules on top of the frozen deployment (fourth revision: optional lure for a unit struck by two or more enemies while alone).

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


def idx(k):
    return int(k[1:])


def reach(u, v):
    return RANGE[u['unit_type_id']] + u['radius'] + v['radius']


def parse(variant):
    cfg = dict(answer=False, stepback=False, gap=2.3, only_idle=True,
               hold=False, hold_muster=False, ready=4.0, margin=0.1, target=False, margin_score=1.25, fmmove=True, lure=False, near=5.0)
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
        info = dict(unanswered=0, stepped=[], backed=[], held=[], band=0, retargeted=[], lured=[])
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
        if cfg['target']:
            # Explicit attack orders: a target one shot from death first, otherwise the one
            # where this shooter's damage is largest (Stalkers do 18 to armoured, 13 to Zealots).
            for a, u in live.items():
                i = idx(a)
                if u['unit_type_id'] == 73 or cmd[i] < 6:
                    continue
                heavy = u['unit_type_id'] == 4

                def damage(v):
                    light = v['unit_type_id'] == 73
                    return (30 if light else 20) if heavy else (13 if light else 18)

                def value(e):
                    v = foes[e]
                    hit = damage(v)
                    return 1000. + hit if v['effective_health'] <= hit else hit
                legal = [e for e in foes if rel[a][e]['smac_attack_available']]
                if len(legal) < 2:
                    continue
                current = 'e' + str(cmd[i] - 6)
                best = max(legal, key=lambda e: (value(e), e == current))
                if best != current and value(best) > value(current) * cfg['margin_score']:
                    cmd[i] = 6 + int(best[1:])
                    info['retargeted'].append(a)
        if cfg['lure'] and not muster:
            # Alone and struck by two or more enemies: walk to the nearest teammate instead of
            # trading, so the pursuers (which keep their target) come under team fire.
            for k, u in live.items():
                threats = [e for e in foes if rel[k][e]['in_enemy_weapon_range']]
                if len(threats) < 2 or cmd[idx(k)] < 6:
                    continue
                mates = [w['position'] for m, w in live.items() if m != k]
                if not mates or min(math.dist(u['position'], p) for p in mates) <= cfg['near']:
                    continue
                goal = min(mates, key=lambda p: math.dist(u['position'], p))
                options = [(math.dist(m['destination'], goal), int(j)) for j, m in s['movement_candidates'][k].items()]
                if options and min(options)[0] < math.dist(u['position'], goal) - .1:
                    cmd[idx(k)] = min(options)[1]
                    info['lured'].append(k)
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
        info = dict(unanswered=0, stepped=[], backed=[], held=[], band=0, retargeted=[], reverted=[])
        if not self.cfg['fmmove']:
            # A ready unit that has a legal target keeps its order instead of the forward model's move.
            events = self.inner.telemetry.get('events') or {}
            for a, change in events.items():
                unit = payload['state']['allies'].get(a)
                if 2 <= change[1] <= 5 and unit and unit['alive'] and unit['weapon_cooldown_loops'] <= 4 and \
                        any(r['smac_attack_available'] for r in payload['state']['relations'][a].values()):
                    orders[int(a[1:])] = change[0]
                    info['reverted'].append(a)
        phase = opening_config.STATE.get('phase', 'combat')
        in_muster = phase == 'muster' and opening_config.STATE.get('controller') == 'muster_contact'
        if phase == 'combat' or (self.cfg['hold'] and self.cfg['hold_muster']):
            orders, info = self.support(payload['state'], list(orders), muster=in_muster)
        self.telemetry = dict(self.inner.telemetry, support=info)
        return orders
