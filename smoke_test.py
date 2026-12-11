#!/usr/bin/env python3
"""Launch a real headless SC2 mini-game and take one no-op action."""

from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path


def main() -> int:
    sc2_path = Path(os.environ.get("SC2PATH", "StarCraftII")).resolve()
    binary = sc2_path / "Versions" / "Base75689" / "SC2_x64"
    map_file = sc2_path / "Maps" / "mini_games" / "MoveToBeacon.SC2Map"

    if not binary.is_file():
        raise FileNotFoundError(f"SC2 binary not found: {binary}")
    if not map_file.is_file():
        raise FileNotFoundError(f"MoveToBeacon map not found: {map_file}")

    from absl import flags

    if not flags.FLAGS.is_parsed():
        flags.FLAGS([sys.argv[0]])

    from pysc2.env import sc2_env
    from pysc2.lib import actions, features

    interface = features.AgentInterfaceFormat(
        feature_dimensions=features.Dimensions(screen=84, minimap=64),
        use_feature_units=True,
    )

    with sc2_env.SC2Env(
        map_name="MoveToBeacon",
        players=[sc2_env.Agent(sc2_env.Race.terran)],
        agent_interface_format=interface,
        step_mul=8,
        game_steps_per_episode=64,
        visualize=False,
    ) as env:
        first = env.reset()[0]
        second = env.step([actions.FUNCTIONS.no_op()])[0]

        result = {
            "status": "PASS",
            "python": platform.python_version(),
            "sc2_path": str(sc2_path),
            "sc2_binary": str(binary),
            "map": "MoveToBeacon",
            "first_step_type": first.step_type.name,
            "second_step_type": second.step_type.name,
            "reward_after_one_action": float(second.reward),
            "available_actions": len(second.observation.available_actions),
        }
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(
            json.dumps(
                {
                    "status": "FAIL",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        raise
