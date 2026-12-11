"""Callable learned option; never resets or steps the caller's environment.

Usage: start(obs92, avail); repeatedly act(obs92, avail), then pass the actual
transition to observe_result(next_obs92, native_done). On done, upper regains
control of the SAME game. This adapter has no rule-based action fallback.
"""
from pathlib import Path
import json

import numpy as np
import torch

from paper_coev.diagnostics.goal_regroup_20261210 import Task, sha
from paper_coev.networks import RecurrentCTDEActorCritic, SinglePolicyRunner


class RegroupOption:
    def __init__(self, checkpoint, contract_path, device='cpu'):
        self.device=torch.device(device)
        contract_path=Path(contract_path)
        self.contract=json.loads(contract_path.read_text())
        self.model,meta=RecurrentCTDEActorCritic.load(Path(checkpoint),self.device)
        assert self.model.obs_dim==97 and self.model.n_agents==5 and self.model.n_actions==11
        assert meta['contract_meta']['task_contract']==sha(contract_path)
        self.runner=SinglePolicyRunner(self.model,1,self.device)
        self.task=None
        self.awaiting_transition=False

    def start(self, obs, avail):
        if self.task is not None:
            raise RuntimeError('An invocation is already active')
        task=Task(np.asarray(obs))
        if task.initial['health']<.999 or task.initial['max_distance']<7.:
            raise ValueError('Outside tested initiation: healthy, dispersed five-unit opening required')
        self.task=task
        self.runner.reset_envs([0],task.observe(np.asarray(obs))[None],np.asarray(avail)[None])
        self.awaiting_transition=False
        return dict(goal=task.goal.tolist(),initial=task.initial)

    def act(self, obs, avail):
        if self.task is None or self.awaiting_transition:
            raise RuntimeError('Start the option and account for each previous transition before acting')
        actions=self.runner.act(self.task.observe(np.asarray(obs))[None],np.asarray(avail)[None],[0],deterministic=True)[0]
        assert np.all(np.asarray(avail)[np.arange(5),actions]>.5)
        self.awaiting_transition=True
        return actions

    def observe_result(self, next_obs, native_done=False):
        if self.task is None or not self.awaiting_transition:
            raise RuntimeError('No outstanding option action')
        reward,done,metrics=self.task.advance(np.asarray(next_obs),native_done,True)
        self.awaiting_transition=False
        if done:
            self.task=None
        return dict(done=done,task_reward=reward,metrics=metrics)
