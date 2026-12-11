"""Generate disjoint natural-opening manifests for Terran and Zerg 5v5.

Seed blocks (311M-316M) are strictly disjoint from all historical 260M-285M manifests.
Formal panels (3 x 100 = 300 each) are sealed and MUST NOT be inspected or tuned on.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path("/home/ubuntu/yunpan/RSI-STAR")
ADAPTER = ROOT / "SMAC_skills/sc2_skill_adapter"
sys.path.insert(0, str(ADAPTER))

from bridge.config import load_config
from bridge.scenarios import generate_manifest, validate_manifest

HERE = Path(__file__).resolve().parent
MANIFEST_DIR = HERE / "manifests"

SPECS = {
    # Terran (311M - 313M)
    "t_dev": ("terran", 300, 311000000),      # Primary dev/ablation panel (300 natural)
    "t_dev2": ("terran", 300, 311100000),     # Secondary dev/hard screening (300 natural)
    "t_val": ("terran", 600, 312000000),      # Untouched validation panel (600 natural)
    "t_formal_1": ("terran", 100, 313000000), # Sealed formal confirmation batch 1
    "t_formal_2": ("terran", 100, 313100000), # Sealed formal confirmation batch 2
    "t_formal_3": ("terran", 100, 313200000), # Sealed formal confirmation batch 3
    # Zerg (314M - 316M)
    "z_dev": ("zerg", 300, 314000000),        # Primary dev/ablation panel (300 natural)
    "z_dev2": ("zerg", 300, 314100000),       # Secondary dev/hard screening (300 natural)
    "z_val": ("zerg", 600, 315000000),        # Untouched validation panel (600 natural)
    "z_formal_1": ("zerg", 100, 316000000),   # Sealed formal confirmation batch 1
    "z_formal_2": ("zerg", 100, 316100000),   # Sealed formal confirmation batch 2
    "z_formal_3": ("zerg", 100, 316200000),   # Sealed formal confirmation batch 3
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main():
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    index = {}
    all_seeds = set()
    for name, (race, count, seed) in SPECS.items():
        path = MANIFEST_DIR / f"{name}.json"
        if path.exists():
            m = json.loads(path.read_text(encoding="utf-8"))
        else:
            cfg = load_config(5, race)
            cfg["unit_balance"] = "native"
            m = generate_manifest(cfg, count, seed)
            validate_manifest(m)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(m, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            tmp.replace(path)
        seeds = [ep["sc2_seed"] for ep in m["episodes"]]
        overlap = all_seeds.intersection(seeds)
        assert not overlap, f"Seed overlap in {name}: {len(overlap)}"
        all_seeds.update(seeds)
        index[name] = {
            "race": race,
            "count": len(seeds),
            "min_seed": min(seeds),
            "max_seed": max(seeds),
            "sha256": sha256_bytes(path.read_bytes()),
        }
        print(f"{name:12s} race={race:6s} n={len(seeds):3d} seeds=[{min(seeds)}..{max(seeds)}] sha={index[name]['sha256'][:12]}")
    (MANIFEST_DIR / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"Total unique seeds across all manifests: {len(all_seeds)}")


if __name__ == "__main__":
    main()
