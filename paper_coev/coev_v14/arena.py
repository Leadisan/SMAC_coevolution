"""One observation-only executor for training, matched interventions and evaluation."""
from collections import Counter
from copy import deepcopy
import hashlib

import numpy as np
import torch
from torch.nn import functional as F

from paper_coev.coev_v9.primitives_v9 import ROLE_TO_ID_V9, extract_live_team_state_v9
from paper_coev.coev_v9.scheduler_v9 import TeamSkillSchedulerV9
from paper_coev.coev_v9.policy_v9 import load_v9_policy
from paper_coev.coev_v10.contracts import augment
from .common import BASE, SLOTS, sha, require
from .contracts import Route, features, visible_xy
from .legacy import FrozenOpening
from .policy import Option, frozen_logits, prior, DIM

MASK_BITS = 1 << np.arange(11)


def load_actors(model, library, device):
    require(sha(model['ckpt']) == model['sha'], 'base hash')
    base = load_v9_policy(model['ckpt'], device)[0].eval().requires_grad_(False)
    actors = {}
    for k, item in library.items():
        if 'ckpt' in item:
            require(sha(item['ckpt']) == item['sha'], 'option hash')
            inherited = 'legacy' in item
            require(not inherited or k == '1', 'invalid inherited actor slot')
            actors[k] = (FrozenOpening() if inherited else Option()).to(device)
            actors[k].load_state_dict(torch.load(item['ckpt'], map_location=device, weights_only=True))
            actors[k].eval().requires_grad_(False)
    return base, actors


def check_groups(groups, live, actors):
    """Refuse assignments whose claimed ownership differs from the executed mask."""
    used = np.zeros_like(live, dtype=bool)
    for k, mask in groups.items():
        require(k in actors and mask.shape == live.shape and mask.dtype == np.bool_, 'invalid role mask')
        require(mask.any() and not (mask & (~live | used)).any(), 'empty, dead or overlapping assignment')
        used |= mask


def fingerprint(obs, avail):
    """Hash unrounded, public observations and the complete legal action mask."""
    h = hashlib.sha256(np.asarray(obs, dtype='<f4').tobytes())
    h.update(np.asarray(avail, dtype='<f4').tobytes())
    return h.hexdigest()[:16]


class Trace:
    """Frame t holds the state before commands t. Frame T has no outgoing actions."""

    def __init__(self):
        self.counts = Counter()
        self.guides = Counter()
        self.attacks = Counter()
        self.edge = Counter()
        self.entries = {}
        self.contact = self.first_loss = None
        self.total = self.parallel = 0
        self.early = {}
        self.final = {}
        self.frames = []
        self.actions = hashlib.sha256()

    def append(self, s, obs, avail, groups=None, guides=None, actions=None):
        terminal = actions is None
        t = int(s['step_idx'])
        live = s['alive']
        n = len(live)
        require(t == len(self.frames) and not self.final, 'trace clock')
        if t == 0:
            self.types = s['utypes'].tolist()
        if self.first_loss is None and live.sum() < n:
            self.first_loss = t
        if self.contact is None and s['enemy_visible']:
            self.contact = t

        hp = np.where(live, s['vit'], 0.)
        shoot = s['shoot']
        summary = dict(step=t, alive=int(live.sum()), hp=round(float(hp.sum()), 3),
                       radius=round(float(s['live_spread']), 3), ready=int(s['can_attack'].sum()),
                       exposed=int((live & (s['utypes'] != 1) & (s['nearest_en_dist'] < .5)).sum()))
        for at in (8, 16, 24):
            if at == t or (terminal and at > t):
                self.early[str(at)] = summary
        if terminal:
            self.final = summary
        # Bit j is set for a legal attack against enemy j. Legality says nothing about cooldown.
        frame = dict(summary, types=self.types, pos=s['xy'].round(3).tolist(),
                     legal=(shoot @ MASK_BITS[:n]).tolist(),
                     avail=((avail > .5) @ MASK_BITS[:n+6]).tolist(),
                     joint=int(shoot.sum(0).max()),
                     enemy=np.where(s['visible'], s['enemy_hp'], -1.).astype(float).round(4).tolist(),
                     nearest=s['nearest_en_dist'].astype(float).round(4).tolist(),
                     roles=[], commands=[], meta=deepcopy(s.get('meta', {})),
                     prefix=self.actions.hexdigest()[:16], obs=fingerprint(obs, avail))
        pos=s['visible_xy'] if 'visible_xy' in s else visible_xy(s)
        frame['enemy_pos']=np.where(s['visible'][:,None],pos,-1.).round(2).tolist()
        frame['hp'] = hp.round(4).tolist()
        self.frames.append(frame)
        if terminal:
            return

        # Recreate rule eligibility from the public inputs at native precision.
        frame['route_inputs'] = dict(xy=s['xy'].tolist(), vit=s['vit'].tolist(),
                                     alive=s['alive'].tolist(), nearest=s['nearest_en_dist'].tolist(),
                                     enemy_hp=s['enemy_hp'].tolist(), splash=int(s['enemy_splash_visible']),
                                     types=s['utypes'].tolist())
        names = ['base'] * n
        for k, mask in groups.items():
            self.entries.setdefault(k, t)
            for i in np.flatnonzero(mask):
                names[i] = k
        frame['roles'] = names
        frame['commands'] = actions.tolist()
        self.total += summary['alive']
        self.parallel += int(len(groups) > 1)
        for i in np.flatnonzero(live):
            self.counts[names[i]] += 1
            self.guides[guides[i]] += 1
            self.attacks[names[i]] += int(actions[i] >= 6)
            self.edge[names[i]] += int(s['edge'][i] and actions[i] == 1)
        self.actions.update(np.asarray(actions, dtype='<i8').tobytes())

    def export(self, route, count):
        require(self.final and len(self.frames) == count + 1, 'terminal trace missing')
        return dict(opening_cell=route.cell, roster=route.roster, contact=self.contact,
                    skill_step_counts=dict(self.counts), guide_counts=dict(self.guides),
                    attacks=dict(self.attacks), edge_stops=dict(self.edge), entries=self.entries,
                    first_loss=self.first_loss, snapshots=self.early, final=self.final, trace=self.frames,
                    total_alive_agent_steps=self.total, total_episode_steps=int(count),
                    parallel_steps=self.parallel, actions_sha256=self.actions.hexdigest())


class Engine:
    def __init__(self, plan, lib, base, actors, workers, device, n=5, training=None):
        self.plan, self.lib, self.base, self.actors = plan, lib, base, actors
        self.sched = TeamSkillSchedulerV9(BASE, SLOTS, None, workers, device)
        self.device, self.n = device, n
        self.la = torch.zeros(workers, n, n + 6, device=device)
        self.h = torch.zeros(workers, n, base.hidden_dim, device=device)
        self.train = training
        self.route = {}
        self.previous = {}
        self.info = {}
        self.batch = None

    def reset_env(self, w, obs, avail):
        self.la[w].zero_()
        self.h[w].zero_()
        self.sched.reset_env(w, obs, avail)
        self.previous[w] = None
        self.route.pop(w, None)
        self.info[w] = Trace()

    def reset_envs(self, env_indices, obs_batch, avail_batch):
        for w, o, a in zip(env_indices, obs_batch, avail_batch, strict=True):
            self.reset_env(w, o, a)

    def on_terminal(self, w, obs, avail):
        s = extract_live_team_state_v9(
            obs, avail, step_idx=self.sched.step_idx[w],
            first_contact_step=self.sched.first_contact_step[w],
            opening_cell=self.sched.opening_cell[w],
        )
        self.info[w].append(augment(s, avail), obs, avail)

    def get_env_telemetry(self, w):
        return self.info[w].export(self.route[w], self.sched.step_idx[w])

    @torch.no_grad()
    def act(self, obs_batch, avail_batch, env_indices, deterministic=True):
        ids = list(env_indices)
        n, b = self.n, len(ids)
        zi = np.zeros((b, n), np.int64)
        ri = np.zeros_like(zi)
        g = np.zeros((b, n, 12), np.float32)
        x = np.zeros((b, n, n + 6, DIM), np.float32)
        masks = {k: np.zeros((b, n), bool) for k in self.actors}
        meta = []
        for j, w in enumerate(ids):
            o, av = obs_batch[j], avail_batch[j]
            orig = self.sched.plan_step_assignments(w, o, av)
            s = augment(orig[0], av)
            if not s['step_idx']:
                self.route[w] = Route(self.plan, self.lib, s)
            rt = self.route[w]
            groups = {k: m for k, m in rt.assign(s).items() if m.any()}
            z, r, _, g[j] = orig[1:5]
            zi[j] = [SLOTS[k] for k in z]
            ri[j] = [ROLE_TO_ID_V9[k] for k in r]
            if groups:
                check_groups(groups, s['alive'], self.actors)
                for k, mask in groups.items():
                    masks[k][j] = mask
                x[j] = features(s, groups, rt.tasks)
            meta.append((s, groups, z))

        def tensor(v):
            return torch.as_tensor(v, device=self.device)
        o = tensor(obs_batch).float()
        av = tensor(avail_batch).float()
        idx = tensor(ids)
        la = self.la.index_select(0, idx)
        h = self.h.index_select(0, idx)
        logits, hn = frozen_logits(
            self.base, o.flatten(0, 1), la.flatten(0, 1), tensor(zi).flatten(),
            tensor(ri).flatten(), tensor(g).flatten(0, 1), h.reshape(1, b*n, -1),
        )
        self.h.index_copy_(0, idx, hn.reshape(b, n, -1))
        logits = logits.view(b, n, -1)
        act = logits.masked_fill(av < .5, -1e9).argmax(-1)
        if self.train is not None or any(m.any() for m in masks.values()):
            x = tensor(x)
            p = prior(logits, av)
            if self.train is not None:
                require(not deterministic, 'training action mode')
                mask = tensor(masks[self.train])
                d = torch.distributions.Categorical(logits=self.actors[self.train](x, p))
                sample = d.sample()
                act = torch.where(mask, sample, act)
                self.batch = (x, p, mask, sample, d.log_prob(sample))
            for k, m in masks.items():
                if k != self.train and m.any():
                    act = torch.where(tensor(m), self.actors[k](x, p).argmax(-1), act)
        self.la.index_copy_(0, idx, F.one_hot(act, num_classes=n+6).float())
        a = act.cpu().numpy()
        for j, (w, (s, groups, z), arr) in enumerate(zip(ids, meta, a, strict=True)):
            self.sched.step_idx[w] += 1
            self.route[w].last = arr.copy()
            self.previous[w] = (s, groups, arr)
            self.info[w].append(s, obs_batch[j], avail_batch[j], groups, z, arr)
        return a
