"""Isolated lower-learning diagnosis. Never edits the production learner or old runs.

Run as a module from RSI-STAR using baselines/.venv-marl/bin/python.
All observations consumed by the reward are allied OWN observations; no enemy oracle.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np
import torch

from paper_coev.config import ROOT, configure_runtime
configure_runtime()
from paper_coev.networks import RecurrentCTDEActorCritic, SinglePolicyRunner
from paper_coev.ppo_trainer import train_mappo_skill
from paper_coev.protocol import paired_stats, save_json
from paper_coev.vec_env import SubprocSMACVecEnv, generate_frozen_panel, get_obs_layout

SOURCE = ROOT / 'paper_coev/runs/v2_protoss_400k_s101'
OUT = ROOT / 'paper_coev/runs/lower_learning_diagnostic_20261210'
DEVICE = torch.device('cpu')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def potential(obs):
    """Phi in [0,2]; fixed denominator includes dead allies. Protoss 5v5 only."""
    own = get_obs_layout('protoss', obs.shape[-2])['own_start']
    return np.asarray(obs[..., own:own+2], dtype=np.float64).mean(axis=(-1, -2)) * 2.


class SurvivalPotential:
    """Native + gamma*Phi(next)-Phi(now), Phi(terminal)=0, no clipping/anneal."""
    def __init__(self, vec, gamma=.99):
        self.vec, self.gamma = vec, gamma
        self.phi = None
        self.steps = self.episodes = 0
        self.abs_bonus = self.raw_return = self.shaped_return = 0.
        self.max_discounted_identity_error = 0.

    def __getattr__(self, name):
        return getattr(self.vec, name)

    def reset_all(self, *args, **kwargs):
        result = self.vec.reset_all(*args, **kwargs)
        self.phi = potential(result[0])
        self.initial_phi = self.phi.copy()
        self.discount = np.ones(self.n_envs)
        self.discounted_bonus = np.zeros(self.n_envs)
        return result

    def step_auto(self, actions):
        obs, state, avail, reward, done, info = self.vec.step_auto(actions)
        next_phi = potential(obs)
        # obs is auto-reset observation on done; never bootstrap its potential.
        bonus = self.gamma * np.where(done, 0., next_phi) - self.phi
        self.discounted_bonus += self.discount * bonus
        self.discount *= self.gamma
        if done.any():
            error = np.abs(self.discounted_bonus[done] + self.initial_phi[done])
            self.max_discounted_identity_error = max(self.max_discounted_identity_error, float(error.max()))
            self.initial_phi[done] = next_phi[done]
            self.discounted_bonus[done] = 0.
            self.discount[done] = 1.
        self.phi = next_phi
        self.steps += self.n_envs
        self.episodes += int(done.sum())
        self.abs_bonus += float(np.abs(bonus).sum())
        self.raw_return += float(reward.sum())
        self.shaped_return += float((reward + bonus).sum())
        return obs, state, avail, (reward + bonus).astype(np.float32), done, info

    def stats(self):
        return dict(steps=self.steps, episodes=self.episodes,
                    mean_abs_bonus=self.abs_bonus / max(1, self.steps),
                    native_reward_sum=self.raw_return, shaped_reward_sum=self.shaped_return,
                    max_discounted_identity_error=self.max_discounted_identity_error)


class AuditRunner(SinglePolicyRunner):
    """Measure distribution on exactly the observations visited by this policy."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.active = self.illegal = self.greedy_agree = self.blind_attack_slots = 0
        self.attack_slots = 0
        self.entropy_sum = self.greedy_mass_sum = 0.

    @torch.no_grad()
    def act(self, obs_batch, avail_batch, env_indices, deterministic=True):
        idx = torch.as_tensor(env_indices)
        b = len(env_indices) * self.n_agents
        obs = torch.as_tensor(obs_batch).reshape(b, -1)
        avail = torch.as_tensor(avail_batch).reshape(b, -1)
        inp = self.model.build_actor_input(obs, self.last_act[idx].reshape(b, -1), self.agent_ids[idx].reshape(b, -1))
        logits, _ = self.model._encode_actor(inp.unsqueeze(0), self.h[:, idx].reshape(1, b, -1))
        dist = torch.distributions.Categorical(logits=logits[0].masked_fill(avail < .5, -1e9))
        active = avail[:, 0] < .5
        self.active += int(active.sum())
        self.entropy_sum += float(dist.entropy()[active].sum())
        self.greedy_mass_sum += float(dist.probs.max(-1).values[active].sum())
        actions = super().act(obs_batch, avail_batch, env_indices, deterministic)
        actions_t = torch.as_tensor(actions).reshape(-1)
        self.greedy_agree += int(((actions_t == dist.probs.argmax(-1)) & active).sum())
        self.illegal += int((avail.gather(1, actions_t[:, None]) < .5).sum())
        enemy = obs[:, 4:49].reshape(b, 5, 9)
        attack_slots = avail[:, 6:] > .5
        self.attack_slots += int(attack_slots.sum())
        self.blind_attack_slots += int((attack_slots & (enemy.abs().sum(-1) == 0)).sum())
        return actions

    def stats(self):
        return dict(active_decisions=self.active, illegal_actions=self.illegal,
                    mean_entropy=self.entropy_sum/max(1, self.active),
                    mean_greedy_mass=self.greedy_mass_sum/max(1, self.active),
                    executed_greedy_fraction=self.greedy_agree/max(1, self.active),
                    shootable_enemy_slots=self.attack_slots,
                    shootable_but_zero_observation_slots=self.blind_attack_slots)


def cpu_checks(bc_path):
    """Actual recurrent actor log-probability replay, including chunk/reset order."""
    torch.manual_seed(61010)
    model, _ = RecurrentCTDEActorCritic.load(bc_path, DEVICE)
    T, E, A, L = 32, 3, 5, 8
    B, H = E*A, model.hidden_dim
    obs = torch.randn(T, B, model.obs_dim)
    state = torch.randn(T, B, model.state_dim)
    avail = (torch.rand(T, B, model.n_actions) > .3).float()
    avail[:, :, 1] = 1.
    masks = torch.ones(T, B, 1)
    masks[0] = 0.
    masks[7, :A] = 0.
    masks[19, A:2*A] = 0.
    ids = torch.eye(A).repeat(E, 1)
    ha = torch.zeros(1, B, H)
    hc = ha.clone()
    la = torch.zeros(B, model.n_actions)
    las, has, hcs, acts, old_logp, values = [], [], [], [], [], []
    with torch.no_grad():
        for t in range(T):
            ha *= masks[t].unsqueeze(0)
            hc *= masks[t].unsqueeze(0)
            la *= masks[t]
            las.append(la.clone()); has.append(ha[0].clone()); hcs.append(hc[0].clone())
            a, lp, v, ha, hc = model.act_step(obs[t], avail[t], la, ids, ha, state[t], hc)
            acts.append(a); old_logp.append(lp); values.append(v)
            la = torch.nn.functional.one_hot(a, model.n_actions).float()
        def chunk(x):
            return x.reshape(T//L, L, E, A, *x.shape[2:]).transpose(0, 1).reshape(L, (T//L)*B, *x.shape[2:])
        lp, _, vn = model.evaluate_sequence(chunk(obs), chunk(state), chunk(avail), chunk(torch.stack(las)),
                    chunk(ids.expand(T, -1, -1)), chunk(torch.stack(acts)),
                    torch.stack(has)[::L].reshape(1, -1, H), torch.stack(hcs)[::L].reshape(1, -1, H), chunk(masks))
        err = float((lp - chunk(torch.stack(old_logp))).abs().max())
        value_err = float((model.value_norm.denormalize(vn) - chunk(torch.stack(values))).abs().max())
    assert err < 3e-5 and value_err < 3e-5, (err, value_err)
    # Pure potential telescope with a terminal state, independent of episode length.
    errors = []
    for n in (1, 7, 120):
        p = np.random.default_rng(n).uniform(0, 2, n+1); p[-1] = 0
        bonus = .99*p[1:] - p[:-1]
        errors.append(abs(float(np.sum(.99**np.arange(n)*bonus)) + p[0]))
    assert max(errors) < 1e-12
    return dict(recurrent_chunk_logprob_max_error=err, recurrent_value_max_error=value_err,
                potential_identity_max_error=max(errors), zero_source_edits=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cpu-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    bc = SOURCE / 'shared_llm_prior_bc/model_final.pt'
    s0 = SOURCE / 'bicoskill/S0_base/model_final.pt'
    checks = cpu_checks(bc)
    save_json(OUT/'cpu_checks.json', checks)
    print('CPU_CHECKS', checks, flush=True)
    if args.cpu_only:
        return
    from baselines.resource_gate import require_idle
    gate = require_idle()
    original_paths = sorted((ROOT/'paper_coev').glob('*.py')) + [ROOT/'paper_coev/DELIVERY_C1.json', ROOT/'baselines/BASELINE_LOCK.json', bc, s0]
    frozen = {str(p.relative_to(ROOT)): sha(p) for p in original_paths if p.exists()}
    panel = generate_frozen_panel(OUT/'panel48.json', 'protoss', 'in_dist', 48, 9_610_100,
                                  study='main', suite='lower_diagnostic_only')
    for p in (SOURCE/'panels').glob('*.json'):
        old = json.loads(p.read_text())
        assert not {c['seed'] for c in panel['cases']} & {c['seed'] for c in old.get('cases', [])}
    raw = OUT/'bc_unsoftened.pt'
    model, metadata = RecurrentCTDEActorCritic.load(bc, DEVICE)
    old_scale = float(model.actor_logit_scale)
    model.actor_logit_scale.fill_(1.)
    model.save(raw, dict(metadata, diagnostic_parent=str(bc), only_change='actor_logit_scale=1'))
    arms = [('ppo_original', bc, False), ('ppo_unsoftened', raw, False), ('ppo_unsoftened_potential', raw, True)]
    settings = dict(total_env_steps=49152, seed=610101, lr=3e-4, lr_end=3e-5, clip_eps=.15,
                    entropy_coef=.02, warmup_critic_updates=4, gamma=.99, gae_lambda=.95,
                    rollout_len=64, chunk_len=16, ppo_epochs=5, num_mini_batch=2,
                    save_every_updates=16, log_interval_updates=8)
    protocol = dict(schema='lower-diagnostic-v1', n_envs=12, device='cpu', panel_sha256=panel['sha256'],
                    source_hashes=frozen, bc_scale=old_scale, settings=settings, gate=gate,
                    arms=[dict(name=n, init=str(p), survival_potential=s) for n,p,s in arms],
                    potential='Phi=2*mean(allied own normalized health and shield); bonus=.99*Phi(next)-Phi(now); Phi(terminal)=0',
                    inference='deterministic, except explicit stochastic diagnostic; strict RequestRestartGame',
                    scope='one training seed; diagnostic panel only; not a final paper test; inherited demonstration budget 16524',
                    evaluation_rng_seed=610909, api_calls=0)
    if (OUT/'protocol.json').exists():
        raise RuntimeError('Refusing to overwrite existing native diagnosis; inspect its status first')
    save_json(OUT/'protocol.json', protocol)
    started = time.time()
    evals = {}
    def evaluate(vec, name, checkpoint, deterministic=True):
        torch.manual_seed(610909); np.random.seed(610909)
        m, _ = RecurrentCTDEActorCritic.load(checkpoint, DEVICE)
        runner = AuditRunner(m, 12, DEVICE)
        result = vec.evaluate_panel(panel, runner, deterministic=deterministic, strict_restart=True)
        result.update(checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint), deterministic=deterministic,
                      action_audit=runner.stats())
        assert result['action_audit']['illegal_actions'] == 0
        save_json(OUT/'evals'/f'{name}.json', result)
        evals[name] = result
        print('EVAL', name, result['wins'], '/', result['n'], result['action_audit'], flush=True)
        save_json(OUT/'progress.json', dict(stage=name, elapsed_s=time.time()-started,
                                         completed={k:v['wins'] for k,v in evals.items()}))
    vec = None
    try:
        vec = SubprocSMACVecEnv(12, base_seed=610100)
        evaluate(vec, 'bc_greedy', bc)
        evaluate(vec, 's0_greedy', s0)
        evaluate(vec, 'bc_stochastic', bc, False)
        evaluate(vec, 'bc_unsoftened_stochastic', raw, False)
        vec.close(); vec = None
        for name, init, shaping in arms:
            vec = SubprocSMACVecEnv(12, base_seed=610100)
            wrapped = SurvivalPotential(vec) if shaping else vec
            trained = train_mappo_skill(wrapped, OUT/name, name, init_ckpt=init, device=DEVICE,
                                       contract_meta=dict(diagnostic=True, survival_potential=shaping), **settings)
            if shaping:
                save_json(OUT/name/'potential_audit.json', wrapped.stats())
                assert wrapped.max_discounted_identity_error < 1e-8
            evaluate(vec, name+'_greedy', trained['ckpt_path'])
            vec.close(); vec = None
        pairs = {f'{a}__{b}':paired_stats(evals[a], evals[b]) for a,b in itertools.combinations(evals,2)}
        changes = [str(p) for p,h in frozen.items() if sha(ROOT/p) != h]
        save_json(OUT/'summary.json', dict(status='complete', elapsed_s=time.time()-started,
            evaluations={k:{x:v[x] for x in ['n','wins','win_rate','ci95','mean_return','by_regime','action_audit']} for k,v in evals.items()},
            pairs=pairs, training_env_steps=3*settings['total_env_steps'], evaluation_games=sum(v['n'] for v in evals.values()),
            protected_source_changes=changes, cpu_checks=checks))
        assert not changes, changes
        print('COMPLETE', OUT, flush=True)
    finally:
        if vec is not None:
            vec.close()


if __name__ == '__main__':
    main()
