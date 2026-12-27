"""Reconstruct lower bounds on V52 regroup training requests. Does not launch SC2."""
import json
from types import SimpleNamespace
import numpy as np
from audit import HERE, RUN, check, panels, read
from paper_coev.coev_v52.run_v52_coev_main import CentroidRegroupEnv
from paper_coev.coev_v5.protocol_v5 import _identity
from paper_coev.protocol import case_to_spec


def main():
    # V41 trainer sets seed * 31 + 17 and steps all 16 workers synchronously.
    # An option lasts at most 24 steps. These prefixes must therefore have
    # been requested even if none of the episodes ever ended early.
    frozen = {_identity(case_to_spec(c)) for p in panels().values() for c in p["cases"]}
    report = {}
    for name in ["shared/rg_v1", "branches/F11/rg_v2", "branches/F01/rg_v2", "branches/F11_ReplayEnd/rg_v2"]:
        m = read(name+"/train_log.json")["meta"]
        stub = SimpleNamespace(n_envs=16, n_agents=5, n_actions=11, race="protoss", state_shape=0,
                               obs_shape=0, set_regime=lambda *a:None)
        env = CentroidRegroupEnv(stub)
        env.set_regime(m["regime"], m["seed"] * 31 + 17)
        prefix = m["env_steps_trained"] // stub.n_envs // env.episode_limit
        dist = []
        overlap = 0
        for i in range(stub.n_envs):
            for _ in range(prefix):
                sp = env._spread_spec(i)
                xy = np.array(sp["ally_start_positions"], dtype=float)
                dist.append(np.linalg.norm(xy-xy.mean(axis=0),axis=1).max())
                overlap += _identity(sp) in frozen
        check(min(dist) >= 4.5, "unexpected fallback reset")
        report[name] = dict(seed=m["seed"], first_per_worker=prefix, requested=len(dist),
                            above_max14=int(np.sum(np.asarray(dist)>14.0)), overlap=overlap,
                            above_max14_fraction=round(float(np.mean(np.asarray(dist)>14.0)), 5))
    print(json.dumps(report, indent=2))
    (HERE/"training_support.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
