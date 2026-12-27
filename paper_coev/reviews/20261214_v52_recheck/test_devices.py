"""Two synthetic forward passes on a non-default device. Does not launch SC2."""
import sys
from pathlib import Path
import numpy as np
import torch

base = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(base/"baselines"),str(base)]
from eval_official_on_panel import build_adapter
from paper_coev.coev_v52.run_v52_baselines import MAPPO_401K_CKPT, QMIX_300K_CKPT

device = torch.device("cuda:1")
info = dict(n_agents=5,n_actions=11,obs_shape=92,state_shape=130,episode_limit=5)
for name,weights in (("qmix",QMIX_300K_CKPT),("mappo",MAPPO_401K_CKPT)):
    adapter = build_adapter(name,weights,"protoss",device,info)
    adapter.reset_episode(**info)
    out = adapter.select_actions(np.zeros((5,92),np.float32),np.ones((5,11),int),np.zeros(130,np.float32),0)
    if out.shape!=(5,) or next(adapter.mac.agent.parameters()).device!=device:
        raise RuntimeError(name)
    print(name,device,"verified")
