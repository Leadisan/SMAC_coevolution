"""Modular Terran policy: Medivac bugfix + spread-with-Medivac fix + calibrated C++ FM.

Zero-diff invariant: variant 'medfix=off|spreadfix=off|fm=off' reproduces frozen
join_line.py identically on every step.
"""
from ctypes import CDLL, POINTER, c_double, c_int
import math
from pathlib import Path
import sys

ROOT = Path("/home/ubuntu/yunpan/RSI-STAR")
HERE = Path(__file__).resolve().parent
for _p in (str(ROOT / "artifacts/races_20261121/terran"), str(ROOT / "artifacts/cycle_20261122/terran")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import join_line
import intercept as intercept_mod
import policy1

KINDS = {48: 1, 51: 2, 54: 3}
SPEED = {48: 1.125, 51: 1.125, 54: 1.25}


def _parse(variant: str):
    cfg = dict(
        medfix="off",      # off | on | spread (spread openings only)
        spreadfix="off",   # off | intercept | muster | muster_all
        fm="off",          # off | on
        fm_len=48,
        fm_moves=1,
        fm_joint=1,
        fm_thr=6.0,
        fm_whp=0.85,
        fm_wshots=0.45,
        fm_wchg=1.2,
        fm_contact=9.5,
    )
    if not variant:
        return cfg
    for item in variant.replace(",", "|").split("|"):
        if not item:
            continue
        k, v = item.split("=", 1)
        if k in ("fm_len", "fm_moves", "fm_joint"):
            cfg[k] = int(v)
        elif k in ("fm_thr", "fm_whp", "fm_wshots", "fm_wchg", "fm_contact"):
            cfg[k] = float(v)
        else:
            cfg[k] = v
    return cfg


class EnemyTracker:
    """Lightweight public-observation enemy pursuit tracker (same principle as Protoss Track)."""

    def __init__(self):
        self.prev = {}
        self.follow = {}

    def update(self, state):
        live = {k: u for k, u in state["allies"].items() if u["alive"] and u["unit_type_id"] != 54}
        if not live:
            live = {k: u for k, u in state["allies"].items() if u["alive"]}
        foes = state["visible_enemies"]
        if not live:
            return
        for e, v in foes.items():
            if v["unit_type_id"] == 54:
                continue
            if self.follow.get(e) not in live:
                self.follow[e] = min(live, key=lambda a: math.dist(live[a]["position"], v["position"]))
            pos = v["position"]
            last = self.prev.get(e)
            self.prev[e] = pos
            if last is not None:
                dx, dy = pos[0] - last[0], pos[1] - last[1]
                sp = math.hypot(dx, dy)
                if sp > 0.30:
                    def score(a):
                        ax, ay = live[a]["position"]
                        d = math.hypot(ax - last[0], ay - last[1])
                        cos = ((ax - last[0]) * dx + (ay - last[1]) * dy) / max(0.01, d * sp)
                        return cos - 0.018 * d + 0.08 * (a == self.follow[e])
                    best = max(live, key=score)
                    if score(best) > score(self.follow[e]) + 0.35:
                        self.follow[e] = best


def _endpoints(state, a):
    u = state["allies"][a]
    o = u["position"]
    sp = SPEED[u["unit_type_id"]]
    out = []
    for k, m in state["movement_candidates"][a].items():
        d = m["destination"]
        n = math.dist(o, d)
        if n > 1e-4:
            out.append((int(k), [o[0] + (d[0] - o[0]) * min(sp, n) / n, o[1] + (d[1] - o[1]) * min(sp, n) / n]))
    return out


def _towards(state, a, pt, margin=0.12):
    o = state["allies"][a]["position"]
    cur = math.dist(o, pt)
    opts = [(math.dist(p, pt), k) for k, p in _endpoints(state, a)]
    if opts and min(opts)[0] < cur - margin:
        return min(opts)[1]
    return 1


class TerranPolicy:
    needs_base = True

    def __init__(self, variant: str):
        self.cfg = _parse(variant)
        self.variant = variant
        self.inc = join_line.TeamPolicy()
        self.spread_intercept = None
        self.tracker = EnemyTracker()
        self.step_age = 0
        self.is_spread = None
        self.has_med = None
        self.muster_anchor = None
        self.muster_done = False
        self.med_assign = {}
        self.lib = None
        if self.cfg["fm"] == "on":
            self.lib = CDLL(str(HERE / "terran_fm.so"))
            self.lib.select_terran.argtypes = [
                POINTER(c_double),
                POINTER(c_int),
                POINTER(c_int),
                POINTER(c_int),
                c_int,
                c_int,
                c_int,
                c_double,
                c_double,
                c_double,
                c_double,
                POINTER(c_int),
                POINTER(c_double),
            ]

    def _init_opening(self, s):
        live = {k: u for k, u in s["allies"].items() if u["alive"]}
        pts = [u["position"] for u in live.values()]
        diam = max(math.dist(a, b) for a in pts for b in pts)
        self.is_spread = diam > 6.0
        self.has_med = any(u["unit_type_id"] == 54 for u in live.values())

        # Choose smart muster anchor for spread+med (or all spread):
        # Pick back-side position near the densest ground+medivac sub-cluster
        if self.is_spread:
            g = [u for u in live.values() if u["unit_type_id"] != 54]
            # Weight Marauders & Medivac higher so fast cluster forms around durable core
            def anchor_cost(u):
                p = u["position"]
                # Prefer closer to team + slightly away from map center (16,16) to buy muster time
                team_d = sum(
                    math.dist(p, v["position"]) * (1.3 if v["unit_type_id"] in (51, 54) else 1.0)
                    for v in live.values()
                )
                center_d = math.dist(p, [16.0, 16.0])
                return team_d - 1.2 * center_d
            best_u = min(live.values(), key=anchor_cost)
            cx = sum(v["position"][0] for v in live.values()) / len(live)
            cy = sum(v["position"][1] for v in live.values()) / len(live)
            ax = 0.65 * best_u["position"][0] + 0.35 * cx
            ay = 0.65 * best_u["position"][1] + 0.35 * cy
            # Push 2.5 units away from map center along x/y so enemy arrives later
            dx, dy = ax - 16.0, ay - 16.0
            n = max(0.1, math.hypot(dx, dy))
            ax = max(2.2, min(29.8, ax + 2.5 * dx / n))
            ay = max(2.2, min(29.8, ay + 2.5 * dy / n))
            self.muster_anchor = [ax, ay]

        if self.cfg["spreadfix"] == "intercept" and self.is_spread and self.has_med:
            self.spread_intercept = intercept_mod.TeamPolicy()

    def _apply_medfix(self, s, acts):
        """Fix multi-Medivac AlreadyTargeted double-healing & smart follow."""
        live = {k: u for k, u in s["allies"].items() if u["alive"]}
        guns = {k: u for k, u in live.items() if u["unit_type_id"] != 54}
        meds = {k: u for k, u in live.items() if u["unit_type_id"] == 54}
        if not meds or not guns:
            return acts
        foes = {e: u for e, u in s["visible_enemies"].items() if u["unit_type_id"] != 54}
        heal_map = {m: {v["target"]: int(k) for k, v in s["heal_candidates"].get(m, {}).items()} for m in meds}

        # Exclusive 1-to-1 Medivac -> ground ally assignment
        assigned = set()
        # Sort Medivacs with fewest legal heal targets first (constrained-first matching)
        for m in sorted(meds, key=lambda x: (len(heal_map[x]), x)):
            origin = meds[m]["position"]
            # Prefer UNASSIGNED legal heal targets first!
            avail_free = [b for b in heal_map[m] if b not in assigned]
            unassigned_wounded = [
                b for b, u in guns.items()
                if b not in assigned and u["health"] < u["max_health"] - 0.5
            ]

            def urgency(b, is_local):
                u = guns[b]
                pos = u["position"]
                d = math.dist(origin, pos)
                missing = u["max_health"] - u["health"]
                ratio = u["health"] / u["max_health"]
                lost = u["health_lost_since_previous_decision"]
                risk = sum(
                    max(0.0, 1.0 - (math.dist(pos, v["position"]) - 5.5) / 5.0)
                    for v in foes.values()
                )
                crit = 4.5 if (ratio < 0.45 and (risk > 0.2 or lost > 0)) else 0.0
                stick = 0.70 if b == self.med_assign.get(m) else 0.0
                mrd = 0.55 if u["unit_type_id"] == 51 else 0.0
                return (
                    (2.5 if is_local else 0.0)
                    + min(5.5, missing / 3.5)
                    + 2.2 * (1.0 - ratio)
                    + crit
                    + 1.3 * min(2.5, risk)
                    + 0.85 * min(3.5, lost / 5.0)
                    + stick
                    + mrd
                    - 0.35 * max(0.0, d - 2.0)
                )

            if avail_free:
                # If there is an unassigned critically wounded ally slightly further away vs a barely scratched local ally, compare!
                best_local = max(avail_free, key=lambda b: urgency(b, True))
                self.med_assign[m] = best_local
                assigned.add(best_local)
                acts[int(m[1:])] = heal_map[m][best_local]
            elif unassigned_wounded:
                # Fly to unassigned wounded teammate instead of spamming AlreadyTargeted!
                best_far = max(unassigned_wounded, key=lambda b: urgency(b, False))
                self.med_assign[m] = best_far
                assigned.add(best_far)
                pt = guns[best_far]["position"]
                acts[int(m[1:])] = _towards(s, m, pt) if math.dist(origin, pt) > 1.8 else 1
            else:
                # Everyone healthy (or single remaining ally already healed by other Medivac):
                # Position behind the most exposed / frontmost unassigned ground ally
                pool = [b for b in guns if b not in assigned] or list(guns)
                best_esc = max(pool, key=lambda b: urgency(b, False))
                self.med_assign[m] = best_esc
                assigned.add(best_esc)
                pt = guns[best_esc]["position"]
                if foes:
                    cl = min(foes.values(), key=lambda v: math.dist(pt, v["position"]))["position"]
                    l = math.dist(pt, cl)
                    if l > 0.1:
                        pt = [
                            max(1.5, min(30.5, pt[0] + (pt[0] - cl[0]) * 1.4 / l)),
                            max(1.5, min(30.5, pt[1] + (pt[1] - cl[1]) * 1.4 / l)),
                        ]
                acts[int(m[1:])] = _towards(s, m, pt) if math.dist(origin, pt) > 1.5 else 1
        return acts

    def _apply_spread_muster(self, s, acts):
        """Clean rally muster for spread openings (especially spread+Medivac)."""
        if self.muster_done:
            return acts, False
        live = {k: u for k, u in s["allies"].items() if u["alive"]}
        guns = {k: u for k, u in live.items() if u["unit_type_id"] != 54}
        meds = {k: u for k, u in live.items() if u["unit_type_id"] == 54}
        foes = {e: u for e, u in s["visible_enemies"].items() if u["unit_type_id"] != 54}
        if not guns:
            self.muster_done = True
            return acts, False

        # Release muster once squad is tight, or >=2 ground units can shoot same combat area, or age > 18
        pts = [u["position"] for u in live.values()]
        max_spread = max(math.dist(a, b) for a in pts for b in pts)
        shooters_with_legal = sum(
            1 for a in guns if any(s["relations"][a][e]["smac_attack_available"] for e in foes)
        )
        if max_spread <= 4.5 or self.step_age >= 18 or (shooters_with_legal >= 2 and max_spread <= 9.0) or len(guns) <= 1:
            self.muster_done = True
            return acts, False

        # During muster: rally everyone to self.muster_anchor; allow safe enroute shots if ready & not outnumbered
        out = list(acts)
        for a, u in live.items():
            i = int(a[1:])
            if u["unit_type_id"] == 54:
                # Medivac heals any wounded ally in range, else rallies to anchor (or wounded ally near anchor)
                hc = s["heal_candidates"].get(a, {})
                if hc:
                    best_k = max(hc, key=lambda k: hc[k]["missing_health"])
                    out[i] = int(best_k)
                else:
                    out[i] = _towards(s, a, self.muster_anchor)
                continue

            # Ground unit: check if isolated & threatened -> retreat/rally strictly toward anchor!
            pos = u["position"]
            near_allies = sum(1 for b, v in guns.items() if b != a and math.dist(pos, v["position"]) <= 6.5)
            near_enemies = [e for e, v in foes.items() if math.dist(pos, v["position"]) <= 7.8]
            legal = [e for e in foes if s["relations"][a][e]["smac_attack_available"]]
            in_reach = [e for e in foes if s["relations"][a][e]["in_weapon_range"]]
            cd = u["weapon_cooldown_loops"]

            # Take an enroute shot ONLY if ready (cd<=3) AND not isolated into a losing 1v2+ fight
            isolated_danger = (near_allies == 0 and len(near_enemies) >= 2) or (
                near_allies == 0 and u["health"] < 0.72 * u["max_health"]
            )
            if not isolated_danger and cd <= 3.0 and (legal or in_reach):
                if legal:
                    tgt = min(legal, key=lambda e: foes[e]["health"] / max(1.0, policy1.damage(u, foes[e])))
                    out[i] = 6 + int(tgt[1:])
                else:
                    out[i] = 1
                continue

            # If already near anchor and enemies visible, hold; else move to anchor
            if math.dist(pos, self.muster_anchor) <= 2.2:
                out[i] = 1
            else:
                out[i] = _towards(s, a, self.muster_anchor)
        return out, True

    def _apply_fm(self, s, acts):
        live = {k: u for k, u in s["allies"].items() if u["alive"]}
        foes = s["visible_enemies"]
        if not live or not foes:
            return acts, 0.0
        ground_foes = {e: v for e, v in foes.items() if v["unit_type_id"] != 54}
        if not ground_foes:
            return acts, 0.0
        min_d = min(s["relations"][a][e]["distance"] for a in live for e in ground_foes)
        if min_d > self.cfg["fm_contact"]:
            return acts, 0.0

        raw = (c_double * 60)()
        mask = (c_int * 55)()
        orig = (c_int * 5)(*acts)
        follows = (c_int * 5)(*([-1] * 5))
        out = (c_int * 5)()
        gain = c_double(0.0)

        for side, units in ((0, live), (5, foes)):
            for k, u in units.items():
                idx = int(k[1:])
                off = (side + idx) * 6
                raw[off : off + 6] = [
                    u["position"][0],
                    u["position"][1],
                    u["health"],
                    u.get("weapon_cooldown_loops", 0.0) if side == 0 else 0.0,
                    u.get("energy", 50.0) if side == 0 else 50.0,
                    KINDS[u["unit_type_id"]],
                ]
                if side == 5:
                    fl = self.tracker.follow.get(k)
                    follows[idx] = int(fl[1:]) if (fl is not None and fl in live) else -1
                else:
                    mask[idx * 11 + 1] = 1
                    for mv in s["movement_candidates"][k]:
                        mask[idx * 11 + int(mv)] = 1
                    if u["unit_type_id"] == 54:
                        for hk in s["heal_candidates"].get(k, {}):
                            mask[idx * 11 + int(hk)] = 1
                    else:
                        for e, r in s["relations"][k].items():
                            if r["smac_attack_available"]:
                                mask[idx * 11 + 6 + int(e[1:])] = 1

        self.lib.select_terran(
            raw,
            mask,
            orig,
            follows,
            self.cfg["fm_len"],
            self.cfg["fm_moves"],
            self.cfg["fm_joint"],
            self.cfg["fm_thr"],
            self.cfg["fm_whp"],
            self.cfg["fm_wshots"],
            self.cfg["fm_wchg"],
            out,
            gain,
        )
        res = [int(out[i]) for i in range(5)]
        return res, float(gain.value)

    def act(self, s, base_acts):
        self.step_age += 1
        if self.is_spread is None:
            self._init_opening(s)
        self.tracker.update(s)

        if self.spread_intercept is not None:
            acts, mode = self.spread_intercept.act(s, base_acts)
        else:
            acts, mode = self.inc.act(s, base_acts)
        acts = list(acts)

        # Optional spread muster override
        mustering = False
        if (self.cfg["spreadfix"] == "muster" and self.is_spread and self.has_med) or (
            self.cfg["spreadfix"] == "muster_all" and self.is_spread
        ):
            acts, mustering = self._apply_spread_muster(s, acts)
            if mustering:
                mode = "spread_muster"

        # Optional Medivac fix (runs both during and after muster if enabled);
        # 'spread' turns it on for spread openings only, compact ones keep the incumbent Medivac control.
        if self.cfg["medfix"] == "on" or (self.cfg["medfix"] == "spread" and self.is_spread):
            acts = self._apply_medfix(s, acts)

        # Optional C++ forward model (skip while still mustering far from contact)
        if self.cfg["fm"] == "on" and not mustering:
            acts, gain = self._apply_fm(s, acts)
            if gain > 0.0:
                mode = f"fm_{gain:.1f}"

        return acts, mode


def make_policy(variant: str):
    return TerranPolicy(variant)
