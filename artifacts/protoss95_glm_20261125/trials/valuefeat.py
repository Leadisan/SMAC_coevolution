"""Public features of a game state at one beat, shared by the offline value model and the in-game gate.

Offline the summaries come from recorded traces; in the game they come from the live payload. Both use this file.
"""
import math

MAXHP = {73: 150., 74: 160., 4: 350.}
RANGE = {73: .1, 74: 6., 4: 7.}
RADIUS = {73: .5, 74: .625, 4: 1.}
NAMES = ['own_hp', 'own_alive', 'foe_hp', 'n_visible', 'lead', 'd4_own', 'd4_foe', 'beat', 'min_own', 'ready', 'exposed',
         'dispersed', 'lead_x_beat']


def unit_hp(u):
    return u[2] + u[3]


def summary(allies, foes, roster_max):
    """allies/foes map a key to [type, [x, y], health, shield, cooldown]."""
    own = sum(unit_hp(u) for u in allies.values())
    alive = len(allies)
    foe = sum(unit_hp(v) / MAXHP[v[0]] for v in foes.values()) / len(foes) if foes else 1.0
    exposed = sum(any(RANGE[v[0]] + RANGE[v[0]] + RADIUS[u[0]] >= math.dist(u[1], v[1]) for v in foes.values()) for u in allies.values())
    return dict(own=own / roster_max, alive=alive / 5., foe=foe, visible=len(foes) / 5., exposed=exposed / 5.,
                min_own=min(unit_hp(u) / MAXHP[u[0]] for u in allies.values()) if allies else 0.,
                ready=sum(u[4] is not None and u[4] <= 8 for u in allies.values()) / max(1, alive))


def vector(s, s4, beat, dispersed):
    lead = s['own'] - s['foe']
    return [s['own'], s['alive'], s['foe'], s['visible'], lead, s['own'] - s4['own'], s['foe'] - s4['foe'], beat / 40., s['min_own'],
            s['ready'], s['exposed'], float(dispersed), lead * beat / 40.]


def features(rows, t, roster_max, dispersed):
    s = summary(rows[t - 1]['allies'], rows[t - 1]['visible_enemies'], roster_max)
    back = rows[t - 5]
    s4 = summary(back['allies'], back['visible_enemies'], roster_max)
    return vector(s, s4, t, dispersed)
