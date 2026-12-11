"""Team-support rules on top of the frozen deployment, plus "fire": a ready ranged unit with a legal target is not sent walking
(in combat when fire=on, while mustering when fire_muster=on).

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
import muster8 as muster3

RANGE = {73: .1, 74: 6., 4: 7.}


def idx(k):
    return int(k[1:])


def reach(u, v):
    return RANGE[u['unit_type_id']] + u['radius'] + v['radius']


MUSTER = ('skip', 'anchor', 'shift', 'layout', 'spacing', 'wait', 'contact', 'close', 'enroute', 'max_age', 'combat')


def parse(variant):
    cfg = dict(answer=False, stepback=False, gap=2.3, only_idle=True,
               hold=False, hold_muster=False, ready=4.0, margin=0.1,
               fire=False, col=False, fire_muster=False, extra=0.0, join=0.0, stand=0.0)
    for item in variant.split('|'):
        if item:
            key, value = item.split('=')
            muster = key in MUSTER and value not in ('on', 'off')
            cfg[key] = value if muster else value == 'on' if value in ('on', 'off') else float(value)
    shown = lambda v: str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)
    cfg['_pass'] = '|'.join('%s=%s' % (k, shown(v)) for k, v in cfg.items()
                           if k.startswith('p_') or k == 'fmt' or k in MUSTER)
    return cfg


class TeamPolicy:
    def __init__(self, variant):
        cfg = parse(variant)
        self.cfg = cfg
        self.variant = variant
        self.inner = muster3.TeamPolicy(cfg['_pass'])
        self.telemetry = {}

    def support(self, s, cmd, muster=False):
        cfg = self.cfg
        live = {k: u for k, u in s['allies'].items() if u['alive']}
        foes = s['visible_enemies']
        info = dict(unanswered=0, stepped=[], backed=[], held=[], band=0)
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
        # 'extra' also holds a ready unit that is still outside that reach, so that a pursuer has to walk into its fire.
            for a, u in live.items():
                i = idx(a)
                if u['unit_type_id'] == 73 or cmd[i] >= 6 or u['weapon_cooldown_loops'] is None or u['weapon_cooldown_loops'] > cfg['ready']:
                    continue
                if any(rel[a][e]['smac_attack_available'] for e in foes):
                    continue
                if any(reach(u, v) - cfg['margin'] + cfg['extra'] >= math.dist(u['position'], v['position']) for v in foes.values()):
                    cmd[i] = 1
                    info['held'].append(a)
        if cfg['stand'] > 0 and muster:
            # While mustering, a unit whose pursuer is at the edge of its reach stands instead of walking on:
            # walking, it is shot during its reload and is ready again only when the pursuer has stepped back out of reach.
            for a, u in live.items():
                i = idx(a)
                if cmd[i] >= 6 or any(rel[a][e]['smac_attack_available'] for e in foes):
                    continue
                if any(reach(u, v) - cfg['margin'] + cfg['stand'] >= math.dist(u['position'], v['position']) for v in foes.values()):
                    cmd[i] = 1
                    info.setdefault('stood', []).append(a)
        if cfg['join'] > 0 and muster and any(
                math.dist(u['position'], v['position']) <= reach(u, v) for u in live.values() for v in foes.values()):
            # An enemy that is already fighting one of us keeps that target until it dies (observed lock model),
            # so a second unit stepping into reach fires at it unopposed. Close the last stretch instead of waiting.
            for a, u in live.items():
                i = idx(a)
                if cmd[i] >= 6 or any(rel[a][e]['smac_attack_available'] for e in foes):
                    continue
                gap = min(math.dist(u['position'], v['position']) - reach(u, v) for v in foes.values())
                if not 0 < gap <= cfg['join']:
                    continue
                options = [(math.dist(m['destination'], v['position']) - reach(u, v), int(j))
                           for j, m in s['movement_candidates'][a].items() for v in foes.values()]
                if options and min(options)[0] < gap - .3:
                    cmd[i] = min(options)[1]
                    info.setdefault('joined', []).append(a)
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
        info = dict(unanswered=0, stepped=[], backed=[], held=[], band=0, joined=[])
        phase = opening_config.STATE.get('phase', 'combat')
        in_muster = phase == 'muster' and opening_config.STATE.get('controller') == 'muster_contact'
        if phase == 'combat' or (self.cfg['hold'] and self.cfg['hold_muster']):
            orders, info = self.support(payload['state'], list(orders), muster=in_muster)
        phase = opening_config.STATE.get('phase', 'combat')
        info['fired'] = []
        if (self.cfg['fire'] and phase == 'combat') or (self.cfg['fire_muster'] and phase != 'combat'):
            orders, fired = self.fire(payload['state'], list(orders), list(base_actions))
            info['fired'] = fired
        self.telemetry = dict(self.inner.telemetry, support=info)
        return orders

    def fire(self, s, cmd, base):
        """A ready ranged unit with a legal target must not be sent walking instead of firing.
        The order it falls back to is the one the forward model replaced, else the base skill's order."""
        cfg = self.cfg
        rel = s['relations']
        events = (self.inner.telemetry or {}).get('events') or {}
        fired = []
        for a, u in s['allies'].items():
            i = idx(a)
            if not u['alive'] or not 2 <= cmd[i] <= 5 or u['weapon_cooldown_loops'] is None \
                    or u['weapon_cooldown_loops'] > cfg['ready']:
                continue
            if u['unit_type_id'] == 73 or (u['unit_type_id'] == 4 and not cfg['col']):
                continue
            event = events.get(a)
            ref = event[0] if event and event[1] == cmd[i] and (event[0] == 1 or event[0] >= 6) else base[i]
            if not (ref == 1 or ref >= 6):
                continue
            if ref >= 6 and not rel[a].get('e' + str(ref - 6), {}).get('smac_attack_available'):
                continue
            cmd[i] = ref
            fired.append(a)
        return cmd, fired
