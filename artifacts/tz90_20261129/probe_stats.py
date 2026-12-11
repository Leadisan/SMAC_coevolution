"""Probe exact native SC2 catalog stats and unit radii for Terran and Zerg 5v5."""
import json
import os
import sys
from pathlib import Path

ROOT = Path("/home/ubuntu/yunpan/RSI-STAR")
ADAPTER = ROOT / "SMAC_skills/sc2_skill_adapter"
sys.path.insert(0, str(ADAPTER))
os.environ["SC2PATH"] = str(ROOT / "StarCraftII")
os.environ["TMPDIR"] = str(ROOT / ".tmp_tz90")
for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
    os.environ.pop(k, None)
os.makedirs(os.environ["TMPDIR"], exist_ok=True)

from absl import flags
if not flags.FLAGS.is_parsed():
    flags.FLAGS(["probe_stats"])

from bridge.config import load_config
from bridge.environment import ReplayableEnv, audit_unit_balance
from bridge.scenarios import generate_manifest

OUT_PATH = Path(__file__).resolve().parent / "unit_stats.json"


def probe_race(race, unit_ids, seed_base):
    cfg = load_config(5, race)
    cfg["unit_balance"] = "native"
    m = generate_manifest(cfg, 20, seed_base)
    stats = {}
    radii = {}
    env = ReplayableEnv(dict(m["env_args"], seed=m["episodes"][0]["sc2_seed"]))
    try:
        for idx, ep in enumerate(m["episodes"]):
            env.reset_record(ep)
            data = env._controller.data()
            if not stats:
                for uid in unit_ids:
                    st = data.unit_stats[uid]
                    stats[uid] = {
                        "name": st.name,
                        "unit_type_id": uid,
                        "movement_speed": st.movement_speed,
                        "armor": st.armor,
                        "attributes": list(st.attributes),
                        "sight_range": st.sight_range,
                        "weapons": [
                            {
                                "type": w.type,
                                "range": w.range,
                                "damage": w.damage,
                                "attacks": w.attacks,
                                "speed": w.speed,
                                "cooldown_loops_at_16": round(w.speed * 16.0, 4),
                                "damage_bonus": [
                                    {"attribute": int(b.attribute), "bonus": float(b.bonus)}
                                    for b in w.damage_bonus
                                ],
                            }
                            for w in st.weapons
                        ],
                    }
            for u in list(env.agents.values()) + list(env.enemies.values()):
                if u.unit_type not in radii:
                    radii[u.unit_type] = {
                        "radius": round(u.radius, 4),
                        "health_max": u.health_max,
                        "shield_max": u.shield_max,
                        "energy_max": u.energy_max,
                        "is_flying": u.is_flying,
                        "cmd_range": env.unit_shoot_range(
                            next(i for i, a in env.agents.items() if a.unit_type == u.unit_type)
                        )
                        if any(a.unit_type == u.unit_type for a in env.agents.values())
                        else None,
                    }
            if len(radii) == len(unit_ids):
                break
    finally:
        env.close()
    for uid in unit_ids:
        stats[uid].update(radii.get(uid, {}))
    return {str(k): v for k, v in stats.items()}


def main():
    result = {
        "terran": probe_race("terran", [48, 51, 54], 310000001),
        "zerg": probe_race("zerg", [105, 107, 9], 310000101),
    }
    OUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
