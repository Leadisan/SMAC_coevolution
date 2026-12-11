"""Next-gen Zerg 5v5 policy:
- Clean tactical base (focus-fire, Hydra Baneling-snipe, anti-splash spread muster,
  isolated-unit rescue, Hydra cooldown kiting vs melee, smart Baneling clump targeting)
- Calibrated C++ counterfactual forward model (zerg_fm.so: exact native radii/cooldowns/splash,
  joint focus-fire, anti-Baneling scatter, multi-unit coordinate descent)

Also supports base=incumbent (wraps frozen forecast.py) or base=clean (our clean Zerg tactical core).
"""
from ctypes import CDLL, POINTER, c_double, c_int
import math
from pathlib import Path
import sys

ROOT = Path("/home/ubuntu/yunpan/RSI-STAR")
HERE = Path(__file__).resolve().parent
Z_OLD = str(ROOT / "artifacts/races_20261121/zerg")
if Z_OLD not in sys.path:
    sys.path.insert(0, Z_OLD)

import dispatch as old_dispatch
import forecast as old_forecast

LING, HYDRA, BANE = 105, 107, 9
KINDS = {LING: 1, HYDRA: 2, BANE: 3}
SPEED_STEP = {LING: 2.953125 * 0.5, HYDRA: 2.25 * 0.5, BANE: 2.5 * 0.5}


def _parse(variant: str):
    cfg = dict(
        base="clean",      # incumbent | tree1 | clean
        fm="on",           # off | on
        fm_len=48,
        fm_moves=2,
        fm_joint=1,
        fm_thr=4.0,
        fm_whp=0.72,
        fm_wshots=0.35,
        fm_wchg=1.0,
        fm_contact=8.5,
        kite="on",
        muster="on",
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


def _endpoints(state, a):
    u = state["allies"][a]
    o = u["position"]
    sp = SPEED_STEP[u["unit_type_id"]]
    out = []
    for k, m in state["movement_candidates"][a].items():
        d = m["destination"]
        n = math.dist(o, d)
        if n > 1e-4:
            out.append((int(k), [o[0] + (d[0] - o[0]) * min(sp, n) / n, o[1] + (d[1] - o[1]) * min(sp, n) / n]))
    return out


def _towards(state, a, pt, margin=0.14):
    o = state["allies"][a]["position"]
    cur = math.dist(o, pt)
    opts = [(math.dist(p, pt), k) for k, p in _endpoints(state, a)]
    if opts and min(opts)[0] < cur - margin:
        return min(opts)[1]
    return 1


class EnemyTracker:
    def __init__(self):
        self.prev = {}
        self.follow = {}

    def update(self, state):
        live = {k: u for k, u in state["allies"].items() if u["alive"]}
        foes = state["visible_enemies"]
        if not live:
            return
        for e, v in foes.items():
            if self.follow.get(e) not in live:
                self.follow[e] = min(live, key=lambda a: math.dist(live[a]["position"], v["position"]))
            pos = v["position"]
            last = self.prev.get(e)
            self.prev[e] = pos
            if last is not None:
                dx, dy = pos[0] - last[0], pos[1] - last[1]
                sp = math.hypot(dx, dy)
                if sp > 0.30:
                    def sc(a):
                        ax, ay = live[a]["position"]
                        d = math.hypot(ax - last[0], ay - last[1])
                        cos = ((ax - last[0]) * dx + (ay - last[1]) * dy) / max(0.01, d * sp)
                        return cos - 0.020 * d + 0.08 * (a == self.follow[e])
                    best = max(live, key=sc)
                    if sc(best) > sc(self.follow[e]) + 0.38:
                        self.follow[e] = best


class CleanZergBase:
    """Clean, Baneling-aware, focus-fire Zerg tactical base policy."""

    def __init__(self, kite=True, muster=True):
        self.kite = kite
        self.muster = muster
        self.age = 0
        self.is_spread = None
        self.has_bane = False
        self.anchor = None
        self.slots = {}
        self.assembled = False

    def _setup(self, s):
        live = {k: u for k, u in s["allies"].items() if u["alive"]}
        pts = [u["position"] for u in live.values()]
        diam = max(math.dist(a, b) for a in pts for b in pts)
        self.is_spread = diam > 6.0
        self.has_bane = any(u["unit_type_id"] == BANE for u in live.values())
        if not self.is_spread or not self.muster:
            self.assembled = True
            return

        # Anchor near Hydralisks (slower, core DPS), shifted back away from map center (16,16)
        hydras = [u["position"] for u in live.values() if u["unit_type_id"] == HYDRA]
        core_pts = hydras if hydras else pts
        cx = sum(p[0] for p in core_pts) / len(core_pts)
        cy = sum(p[1] for p in core_pts) / len(core_pts)
        all_cx = sum(p[0] for p in pts) / len(pts)
        all_cy = sum(p[1] for p in pts) / len(pts)
        ax = 0.65 * cx + 0.35 * all_cx
        ay = 0.65 * cy + 0.35 * all_cy
        dx, dy = ax - 16.0, ay - 16.0
        n = max(0.1, math.hypot(dx, dy))
        shift = 3.5 if diam > 10.0 else 2.0
        ax = max(2.5, min(29.5, ax + shift * dx / n))
        ay = max(2.5, min(29.5, ay + shift * dy / n))
        self.anchor = [ax, ay]

        # Spaced formation slots around anchor (wider spacing when Banelings exist to prevent splash wipe!)
        # Direction toward center = (ux, uy), perpendicular = (-uy, ux)
        ux, uy = -dx / n, -dy / n
        px, py = -uy, ux
        spacing = 3.1 if self.has_bane else 1.5
        h_ids = [k for k, u in sorted(live.items()) if u["unit_type_id"] == HYDRA]
        l_ids = [k for k, u in sorted(live.items()) if u["unit_type_id"] != HYDRA]
        for idx_h, k in enumerate(h_ids):
            off = (idx_h - 0.5 * (len(h_ids) - 1)) * spacing
            sx = max(1.8, min(30.2, ax + off * px - 0.6 * ux))
            sy = max(1.8, min(30.2, ay + off * py - 0.6 * uy))
            self.slots[k] = [sx, sy]
        for idx_l, k in enumerate(l_ids):
            off = (idx_l - 0.5 * (len(l_ids) - 1)) * (2.6 if self.has_bane else 1.4)
            fwd = 2.0 if self.has_bane else 1.1
            sx = max(1.8, min(30.2, ax + off * px + fwd * ux))
            sy = max(1.8, min(30.2, ay + off * py + fwd * uy))
            self.slots[k] = [sx, sy]

    def act(self, s, tracker: EnemyTracker):
        self.age += 1
        live = {k: u for k, u in s["allies"].items() if u["alive"]}
        foes = s["visible_enemies"]
        out = [0] * 5
        if not live:
            return out, "end"
        if self.is_spread is None:
            self._setup(s)

        # Check muster release
        if not self.assembled:
            pts = [u["position"] for u in live.values()]
            max_slot_err = max(math.dist(live[k]["position"], self.slots.get(k, self.anchor)) for k in live)
            shooters = sum(
                1 for k, u in live.items()
                if u["unit_type_id"] == HYDRA and any(s["relations"][k][e]["in_weapon_range"] for e in foes)
            )
            min_foe_d = min((s["relations"][k][e]["distance"] for k in live for e in foes), default=99.0)
            if (
                max_slot_err <= 2.6
                or self.age >= 16
                or len(live) <= 2
                or (shooters >= 2 and max_slot_err <= 5.5)
                or (min_foe_d <= 5.2 and max_slot_err <= 5.0)
            ):
                self.assembled = True

        # During spread muster: move to spaced slots, rescue isolated forward units, take safe ready Hydra shots
        if not self.assembled:
            for k, u in live.items():
                i = int(k[1:])
                pos = u["position"]
                uid = u["unit_type_id"]
                rel = s["relations"][k]
                slot = self.slots.get(k, self.anchor)
                near_allies = sum(1 for b, v in live.items() if b != k and math.dist(pos, v["position"]) <= 6.0)
                near_foes = [e for e, v in foes.items() if rel[e]["distance"] <= 7.2]
                near_banes = [e for e, v in foes.items() if v["unit_type_id"] == BANE and rel[e]["distance"] <= 4.8]

                # Isolated forward unit under threat MUST flee toward anchor immediately!
                if near_allies == 0 and (len(near_foes) >= 2 or near_banes):
                    out[i] = _towards(s, k, self.anchor)
                    continue
                # Safe ready Hydra shot enroute (snipe Banelings or free poke!)
                if uid == HYDRA and u["weapon_cooldown_loops"] <= 3.0 and foes and not near_banes:
                    legal = [e for e in foes if rel[e]["smac_attack_available"]]
                    in_r = [e for e in foes if rel[e]["in_weapon_range"]]
                    if legal:
                        tgt = min(legal, key=lambda e: (foes[e]["unit_type_id"] != BANE, foes[e]["health"], rel[e]["distance"]))
                        out[i] = 6 + int(tgt[1:])
                        continue
                    elif in_r:
                        out[i] = 1
                        continue
                if math.dist(pos, slot) <= 1.2:
                    out[i] = 1
                else:
                    out[i] = _towards(s, k, slot)
            return out, "z_muster"

        # === COMBAT PHASE ===
        if not foes:
            # Move cohesively toward search location (keeping spacing if Baneling roster)
            for k, u in live.items():
                out[int(k[1:])] = _towards(s, k, s["search_location"])
            return out, "z_search"

        # Identify enemy Banelings
        e_banes = {e: v for e, v in foes.items() if v["unit_type_id"] == BANE}
        hydras = {k: u for k, u in live.items() if u["unit_type_id"] == HYDRA}
        centroid = [
            sum(u["position"][0] for u in live.values()) / len(live),
            sum(u["position"][1] for u in live.values()) / len(live),
        ]

        # Global team focus-fire target selection (prevents Hydra split-fire!)
        # Score each enemy by: approaching Baneling priority, focus coverage, TTK, low HP
        def global_target_score(e):
            v = foes[e]
            t = v["unit_type_id"]
            # How many Hydras can shoot or almost shoot e?
            h_legal = sum(1 for k in hydras if s["relations"][k][e]["smac_attack_available"])
            h_reach = sum(1 for k in hydras if s["relations"][k][e]["in_weapon_range"])
            l_near = sum(
                1 for k, u in live.items()
                if u["unit_type_id"] == LING and s["relations"][k][e]["distance"] <= 3.0
            )
            min_d = min(s["relations"][k][e]["distance"] for k in live)
            hp = v["health"]
            # Approaching Baneling that Hydras can kill before impact = TOP PRIORITY!
            bane_bonus = 0.0
            if t == BANE and h_reach >= 1 and min_d <= 7.0:
                bane_bonus = -9.0 - 2.0 * h_legal
            return (
                0.065 * hp
                + 0.45 * min_d
                - 1.8 * h_legal
                - 0.9 * h_reach
                - 0.5 * l_near
                + bane_bonus
            )

        ranked_foes = sorted(foes.keys(), key=global_target_score)
        reserved_dmg = {e: 0.0 for e in foes}

        # Assign Hydralisks first (coordinated focus-fire & anti-Baneling / anti-Ling kite), then Lings, then Banes
        order = sorted(
            live.keys(),
            key=lambda k: (0 if live[k]["unit_type_id"] == HYDRA else 1 if live[k]["unit_type_id"] == LING else 2,
                           live[k]["weapon_cooldown_loops"], k),
        )

        for k in order:
            u = live[k]
            i = int(k[1:])
            uid = u["unit_type_id"]
            pos = u["position"]
            cd = u["weapon_cooldown_loops"]
            rel = s["relations"][k]
            legal = [e for e in foes if rel[e]["smac_attack_available"]]
            in_reach = [e for e in foes if rel[e]["in_weapon_range"]]

            # --- BANELING LOGIC ---
            if uid == BANE:
                # Score visible enemies by splash cluster value (avoid wasting on lone Baneling!)
                def bane_score(e):
                    v = foes[e]
                    d = rel[e]["distance"]
                    clump = sum(
                        (1.6 if w["unit_type_id"] == HYDRA else 1.25 if w["unit_type_id"] == LING else 0.35)
                        for w in foes.values()
                        if math.dist(v["position"], w["position"]) <= 2.65
                    )
                    # Bonus if target is pinned by allied Zergling
                    pinned = any(
                        b != k and live[b]["unit_type_id"] == LING and math.dist(live[b]["position"], v["position"]) <= 1.8
                        for b in live
                    )
                    return d - 2.5 * clump - 1.2 * pinned + (2.5 if v["unit_type_id"] == BANE else 0.0)
                if legal:
                    tgt = min(legal, key=bane_score)
                    out[i] = 6 + int(tgt[1:])
                else:
                    tgt = min(foes, key=bane_score)
                    out[i] = _towards(s, k, foes[tgt]["position"])
                continue

            # --- ANTI-BANELING EVASION & SPREAD (for Hydras and Lings) ---
            close_banes = [e for e in e_banes if rel[e]["distance"] <= (3.8 if uid == HYDRA else 3.6)]
            if self.kite and close_banes:
                # If Hydra can literally kill the Baneling RIGHT NOW (cd<=2, legal, remaining hp<=12), SHOOT IT!
                killable_bane = [
                    e for e in close_banes
                    if uid == HYDRA and cd <= 2.0 and e in legal and foes[e]["health"] - reserved_dmg[e] <= 12.1
                ]
                if killable_bane:
                    tgt = killable_bane[0]
                    out[i] = 6 + int(tgt[1:])
                    reserved_dmg[tgt] += 12.0
                    continue
                # Otherwise flee away from Baneling AND spread away from other Hydras!
                def esc_bane(q):
                    bd = min(math.dist(q, foes[e]["position"]) for e in close_banes)
                    # Spread penalty if too close to another friendly Hydra/Ling during Baneling threat
                    crowd = sum(
                        max(0.0, 2.9 - math.dist(q, live[b]["position"]))
                        for b in live
                        if b != k and live[b]["unit_type_id"] != BANE
                    )
                    wall = min(q[0], 32.0 - q[0], q[1], 32.0 - q[1])
                    return bd - 0.55 * crowd + 0.20 * min(3.0, wall)
                opts = [(esc_bane(q), mv) for mv, q in _endpoints(s, k)]
                if opts and max(opts)[0] > esc_bane(pos) + 0.08:
                    out[i] = max(opts)[1]
                    continue

            # --- HYDRALISK COOLDOWN KITING vs APPROACHING ZERGLINGS ---
            if self.kite and uid == HYDRA and cd > 4.0:
                close_lings = [
                    e for e, v in foes.items()
                    if v["unit_type_id"] == LING and rel[e]["distance"] <= 3.6
                ]
                if close_lings:
                    def kite_sc(q):
                        ld = min(math.dist(q, foes[e]["position"]) for e in close_lings)
                        wall = min(q[0], 32.0 - q[0], q[1], 32.0 - q[1])
                        return ld + 0.25 * min(3.0, wall) - 0.06 * math.dist(q, centroid)
                    opts = [(kite_sc(q), mv) for mv, q in _endpoints(s, k)]
                    if opts and max(opts)[0] > kite_sc(pos) + 0.10:
                        out[i] = max(opts)[1]
                        continue

            # --- EXPLICIT FOCUS-FIRE WHEN LEGAL ---
            if legal:
                dmg_val = 12.0 if uid == HYDRA else 5.0
                def pick_legal(e):
                    v = foes[e]
                    rem = v["health"] - reserved_dmg[e]
                    overkill = 1 if rem <= 0.1 else 0
                    can_kill = 0 if (0.1 < rem <= dmg_val + 0.1) else 1
                    bane_snipe = 0 if (uid == HYDRA and v["unit_type_id"] == BANE) else 1
                    bane_avoid = 1 if (uid == LING and v["unit_type_id"] == BANE) else 0
                    g_rank = ranked_foes.index(e)
                    return (overkill, bane_avoid, bane_snipe, can_kill, g_rank, rem, rel[e]["distance"])
                tgt = min(legal, key=pick_legal)
                out[i] = 6 + int(tgt[1:])
                if cd <= 8.0:
                    reserved_dmg[tgt] += dmg_val
                continue

            # --- NATIVE RANGE ANNULUS STOP-FIRE FOR READY HYDRALISKS (5.0 < dist <= 6.25) ---
            if uid == HYDRA and in_reach and cd <= 4.0:
                out[i] = 1
                continue

            # --- APPROACH PRIMARY TARGET (step into explicit command range <= 5.0 for coordinated focus-fire!) ---
            # For Zerglings, avoid approaching enemy Baneling unless it's the only enemy
            non_bane = [e for e in ranked_foes if foes[e]["unit_type_id"] != BANE]
            tgt = (non_bane[0] if (uid == LING and non_bane) else ranked_foes[0])
            out[i] = _towards(s, k, foes[tgt]["position"])

        return out, "z_combat"


class ZergPolicy:
    needs_base = False

    def __init__(self, variant: str):
        self.cfg = _parse(variant)
        self.variant = variant
        self.tracker = EnemyTracker()
        self.base_kind = self.cfg["base"]
        if self.base_kind == "incumbent":
            self.base_pol = old_forecast.Policy("forecast")
        elif self.base_kind == "tree1":
            self.base_pol = old_dispatch.Router("tree1")
        else:
            self.base_pol = CleanZergBase(kite=(self.cfg["kite"] == "on"), muster=(self.cfg["muster"] == "on"))
        self.lib = None
        if self.cfg["fm"] == "on":
            self.lib = CDLL(str(HERE / "zerg_fm.so"))
            self.lib.select_zerg.argtypes = [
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

    def _apply_fm(self, s, acts):
        live = {k: u for k, u in s["allies"].items() if u["alive"]}
        foes = s["visible_enemies"]
        if not live or not foes:
            return acts, 0.0
        min_d = min(s["relations"][a][e]["distance"] for a in live for e in foes)
        if min_d > self.cfg["fm_contact"]:
            return acts, 0.0

        raw = (c_double * 50)()
        mask = (c_int * 55)()
        orig = (c_int * 5)(*acts)
        follows = (c_int * 5)(*([-1] * 5))
        out = (c_int * 5)()
        gain = c_double(0.0)

        for side, units in ((0, live), (5, foes)):
            for k, u in units.items():
                idx = int(k[1:])
                off = (side + idx) * 5
                raw[off : off + 5] = [
                    u["position"][0],
                    u["position"][1],
                    u["health"],
                    u.get("weapon_cooldown_loops", 0.0) if side == 0 else 0.0,
                    KINDS[u["unit_type_id"]],
                ]
                if side == 5:
                    fl = self.tracker.follow.get(k)
                    follows[idx] = int(fl[1:]) if (fl is not None and fl in live) else -1
                else:
                    mask[idx * 11 + 1] = 1
                    for mv in s["movement_candidates"][k]:
                        mask[idx * 11 + int(mv)] = 1
                    for e, r in s["relations"][k].items():
                        if r["smac_attack_available"]:
                            mask[idx * 11 + 6 + int(e[1:])] = 1

        self.lib.select_zerg(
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
        return [int(out[i]) for i in range(5)], float(gain.value)

    def act(self, s, base_acts=None):
        self.tracker.update(s)
        if self.base_kind in ("incumbent", "tree1"):
            acts, mode = self.base_pol.act(s, base_acts)
            acts = list(acts)
            mustering = False
        else:
            acts, mode = self.base_pol.act(s, self.tracker)
            mustering = (mode == "z_muster")

        if self.cfg["fm"] == "on" and not mustering:
            acts, gain = self._apply_fm(s, acts)
            if gain > 0.0:
                mode = f"zfm_{gain:.1f}"
        return acts, mode


def make_policy(variant: str):
    return ZergPolicy(variant)
