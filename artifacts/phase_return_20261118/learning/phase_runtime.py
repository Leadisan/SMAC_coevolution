"""A phase-local residual above the original v8 Stalker option in native SC2."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ORIGINAL = ROOT / 'artifacts/skill_training_20261118/learning'
sys.path.insert(0, str(ORIGINAL))
from policy import HIDDEN, Policy, load_json, sha
from runtime import BASE, Match, bind

BASE_POLICY = ORIGINAL / 'guided/seed-172/checkpoints/v8.json'
BASE_CHECKPOINT = BASE_POLICY.with_suffix('.pt')
BASE_SHA = '7a3639126ee039ad1519b975e1cc155b3f084509189b84fa561e984af1f49a18'
RESIDUAL_DIM = 12


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


class PhasePolicy:
    def __init__(self, head=None):
        assert sha(BASE_POLICY) == BASE_SHA
        self.base = Policy.load(BASE_POLICY)
        self.head = head
        if head is not None:
            assert head['base_sha256'] == BASE_SHA
            self.weight = np.asarray(head['weight'], np.float32)
            self.bias = np.asarray(head['bias'], np.float32)
            assert self.weight.shape == (RESIDUAL_DIM,HIDDEN) and self.bias.shape == (RESIDUAL_DIM,)
            assert np.isfinite(self.weight).all() and np.isfinite(self.bias).all()
        self.reset()

    @classmethod
    def parent(cls):
        return cls()

    @classmethod
    def load(cls, path):
        return cls(load_json(path))

    def reset(self):
        self.base.reset()
        self.last = None

    def act(self, obs, mask, rng, deterministic):
        # Always advance the exact frozen original RNN from the actual observation
        # and the actual last joint action; its argmax consumes no random numbers.
        parent_action, parent_logp, pre = self.base.act(obs, mask, rng, True)
        h = self.base.hidden
        raw = self.base.w['head.weight'] @ h + self.base.w['head.bias']
        bound = 6 + self.target
        eligible = self.prior_accepted_move and self.cd <= 8 and bool(mask[bound])
        used = eligible and self.head is not None
        logits = raw.copy()
        if used:
            correction = self.weight @ h + self.bias
            logits += correction[:11]
            logits[bound] += correction[11]
        masked = np.where(mask, logits, -1e9)
        p = np.exp((masked-masked.max()).astype(np.float64))
        p /= p.sum()
        action = int(rng.choice(11,p=p)) if used and not deterministic else int(np.argmax(masked))
        if not used:
            assert action == parent_action and abs(np.log(p[action])-parent_logp) < 1e-10
        self.last = dict(parent_action=parent_action, hidden_before_sha256=digest(pre),
                         hidden_after_sha256=digest(h), hidden=h, base_logits=raw, eligible=bool(eligible),
                         used=bool(used), bound=bound, parent_bound_logit=float(raw[bound]),
                         final_bound_logit=float(logits[bound]),parent_bound_probability=float(
                             self._bound_prob(raw, mask, bound)), final_bound_probability=float(p[bound]))
        return action, float(np.log(p[action])), pre

    @staticmethod
    def _bound_prob(raw, mask, bound):
        legal = np.where(mask, raw, -1e9)
        prob = np.exp((legal-legal.max()).astype(np.float64))
        return prob[bound]/prob.sum()


class PhaseMatch(Match):
    """Option lifetime and owner selection stay in the original environment adapter."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.accepted_move = False

    def step(self, deterministic=True):
        bound = self.option[:2] if self.option is not None else bind(self.payload, self.plan)
        if self.option is None:
            self.accepted_move = False
        if bound is not None and self.policy is not None:
            owner, target = bound
            self.policy.target = target
            self.policy.cd = self.payload['state']['allies'][f'u{owner}']['weapon_cooldown_loops']
            self.policy.prior_accepted_move = self.accepted_move
        row, token = super().step(deterministic=deterministic)
        row.update(phase_eligible=False, phase_used=False, phase_prior_accepted_move=False)
        if row['owner'] is not None and self.policy is not None:
            data = self.policy.last
            assert bound[0] == row['owner'] and bound[1] == row['target']
            assert self.policy.cd == row['owner_cd']
            row.update(phase_prior_accepted_move=self.accepted_move, phase_eligible=data['eligible'],
                       phase_used=data['used'], parent_owner_action=data['parent_action'],
                       bound_target_action=data['bound'], parent_hidden_before_sha256=data['hidden_before_sha256'],
                       parent_hidden_after_sha256=data['hidden_after_sha256'],
                       parent_bound_probability=data['parent_bound_probability'],
                       final_bound_probability=data['final_bound_probability'])
            if token is not None:
                token.update(base_logits=data['base_logits'].tolist(), parent_hidden_after=data['hidden'].tolist(),
                             return_eligible=data['eligible'], bound_action=data['bound'],
                             invocation=row['invocation'])
            if row['owner_cd'] > 8 and 2 <= row['owner_action'] <= 5 and row['native_submissions'][row['owner']] == 'accepted':
                self.accepted_move = True
        return row, token
