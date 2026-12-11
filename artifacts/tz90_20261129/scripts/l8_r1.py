"""Work order #L-8, phase B: Round 1 Zerg exploration comparison through rl_v4 (G-7), three arms x two seeds.

  l8_r1.py [--stages PLAN] [--kl K] [--group-baseline B] [--terminal-hp-coef H] [--gens 10] [--first 4000] [--gpu 1]

  r1_base     --num-latents 0 --rnd-coef 0.0  --group-size 2
  r1_rnd      --num-latents 0 --rnd-coef 0.05 --group-size 2
  r1_latent4  --num-latents 4 --latent-init-scale 0.05 --rnd-coef 0.0 --group-size 4 --latent-policy round_robin

One generation of one group is 400 trajectories on one block of z_ppo_train_12k.json (group-size 2: the first 200
openings twice; latent4, group-size 4: the first 100 openings four times, z = 0,1,2,3 by round robin), sampled by 20
independent rl_v4.rollout processes, then one rl_v4.ppo_train run on a single GPU. All groups start from the BC base
zerg_rl/runs/bc_s3_h128/model_best.pt, run 10 generations x 400 trajectories with epochs 2, batch 8, lr 5e-5, entropy
0.005, and share the KL / group-baseline / terminal-HP flags of the best A3 arm.

PLAN is semicolon-separated stages; a stage is one or more groups joined by '+' whose generations alternate, so that
each training runs while the other groups sample (a group alone waits for its own training between generations).
After a stage's generations the evaluations run in the listed order: greedy games on z_dev 300 + z_dev2 300, for a
latent group with every fixed z. Only one sampling or evaluation job of this run exists at any moment, so SC2
processes are never stacked. A stage is started only when its whole budget fits before 7.0 h (a two-group stage that
does not fit is tried without its last groups); inside a stage nothing new starts once STOP exists (6.5 h) unless
the whole stage still fits before 7.25 h.

Where the delivered rl_v4 needed a launcher (this work order's own files; nothing under rl_v3/, rl_v4/ or zerg_rl/
is modified):
  * training-purpose collection runs through scripts/l8_rlv4_collect.py: the SC2 interpreter has no torch, which
    rl_v4.rollout imports for its panel admission (rl_v4.data -> rl_v3.data -> torch);
  * K=0 training runs through scripts/l8_rlv4_train.py: the delivered 1e-6 replay tolerance is below the float32
    cross-backend deviation of these trained K=0 checkpoints (5e-6 to 9e-6 on real generations); the launcher uses
    2e-5 for K=0 only, K>0 keeps 1e-6.
Outputs are physically under rl_v4/runs/r1_explore (rl_v4 refuses outputs anywhere else) and reachable at
zerg_rl/runs/r1_explore through a symbolic link created here. Resumable: a driver started again with the same
command keeps every finished episode, checkpoint and evaluation. Curve of every group: <group>/curve.jsonl.
--per-gen / --eval-count / --workers / --base-dir exist for a small end-to-end check of this driver only.
"""
import argparse
import importlib.util
import json
import math
import os
import re
import sys
import time
from pathlib import Path

TZ = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129')
RS = TZ.parents[1]
S = RS / 'artifacts/protoss95_glm_20261125'
STATE = TZ / 'scripts/l8_state'
LAUNCH = TZ / 'scripts'
T0 = int(os.environ.get('L8_T0', 1796535960))                                   # 2026-12-06 13:46:00
FINISH_BY_S, WRAP_UP_S = 7.0 * 3600, 7.25 * 3600
MANIFEST = TZ / 'manifests/z_ppo_train_12k.json'
INIT_PT = TZ / 'zerg_rl/runs/bc_s3_h128/model_best.pt'
INIT_NPZ = TZ / 'zerg_rl/runs/bc_s3_h128/model_best.npz'
DEV = {'z_dev': TZ / 'manifests/z_dev.json', 'z_dev2': TZ / 'manifests/z_dev2.json'}
OUTCOMES = ('win', 'loss', 'draw', 'tie', 'timeout')
ARM = {
    'base': dict(latents=0, group=2, rnd=0., policy=None, init_scale=0.),
    'rnd': dict(latents=0, group=2, rnd=0.05, policy=None, init_scale=0.),
    'latent4': dict(latents=4, group=4, rnd=0., policy='round_robin', init_scale=0.05),
}
DEFAULT_PLAN = 'r1_base_s101+r1_rnd_s101;r1_base_s202+r1_latent4_s101+r1_latent4_s202;r1_rnd_s202'
PER_GEN, EVAL_COUNT, WORKERS, PHASE = 400, 300, 20, 'r1'
BASE_DIR = S / 'rl_v4/runs/r1_explore'
LINK = TZ / 'zerg_rl/runs/r1_explore'

spec = importlib.util.spec_from_file_location('rlv3_orchestrator', S / 'trials/rlv3_orchestrator.py')
orch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(orch)


def elapsed():
    return int(time.time()) - T0


def hhmmss(seconds):
    return '%d:%02d:%02d' % (seconds // 3600, seconds // 60 % 60, seconds % 60)


def log(message):
    line = '%s +%s %s' % (time.strftime('%T'), hhmmss(elapsed()), message)
    print(line, flush=True)
    with (TZ / 'logs/l8_r1_driver.log').open('a') as handle:
        handle.write(line + '\n')


def progress(**fields):
    path = STATE / 'progress.json'
    state = json.loads(path.read_text()) if path.is_file() else {}
    state.update(fields, time=time.strftime('%T'), elapsed_s=elapsed())
    path.write_text(json.dumps(state, indent=1))


def child_env(gpu=None):
    env = orch.child_env(gpu)
    for key in ('TMPDIR', 'TMP', 'TEMP'):              # rl_v4 pins its own .tmp_rlv4 anyway
        env[key] = str(RS / '.tmp_l8')
    return env


def may_start(seconds, limit):
    """Nothing once STOP exists for a reason other than the time guard; with the time guard only what still fits."""
    marker = STATE / 'STOP'
    return not marker.exists() or ('time guard' in (STATE / 'STOP.reason').read_text() and elapsed() + seconds <= limit)


def guard(seconds):
    return may_start(seconds, WRAP_UP_S)


def slices(first, total, workers):
    base, extra = divmod(total, workers)
    out, start = [], first
    for worker in range(workers):
        count = base + (1 if worker < extra else 0)
        if count:
            out.append(dict(worker=worker, first=start, count=count, name='w%02d' % worker))
            start += count
    return out


def episode_dir(folder, position, member):
    return folder / ('%05d_%03d' % (position, member))     # rl_v4's episode folder name


def finished(folder, position, group):
    return all((episode_dir(folder, position, m) / 'result.json').is_file() and (episode_dir(folder, position, m) / 'episode.npz').is_file()
               for m in range(group))


def fresh_name(root, base):
    name, k = base, 1
    while (root / name).exists() or (root / (name + '.log')).exists():
        name, k = '%s_%d' % (base, k), k + 1
    return name


def split_jobs(root, positions, tag):
    limit = max(1, -(-len(positions) // WORKERS))
    jobs = []
    for first, count in orch.runs(positions):
        for start in range(first, first + count, limit):
            jobs.append(dict(first=start, count=min(limit, first + count - start), name=fresh_name(root, '%s%02d' % (tag, len(jobs)))))
    return jobs


def move_aside(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    source.rename(target)


def play(root, jobs, make_argv, group, env, arm, retries=3):
    """Run the jobs; the positions a failed process left (an SC2 start or connection failure) are relaunched over
    several fresh processes, so that no process gets more than a twentieth of them."""
    history = []
    with orch.Watchdog() as dog:
        for attempt in range(retries + 1):
            for job in jobs:
                dog.spawn(make_argv(root, job), root / (job['name'] + '.log'), env)
            history += jobs
            dog.wait_all()
            left = sorted({p for job in history for p in range(job['first'], job['first'] + job['count'])
                           if not any(finished(root / done['name'], p, group) for done in history)})
            if not left:
                break
            failed = [child for child in dog.children if child.returncode != 0]
            if attempt == retries or not failed or (STATE / ('ARM_STOP_%s' % arm)).exists():
                raise SystemExit('%d positions still unfinished under %s after %d attempt(s), %d failed process(es)' % (len(left), root, attempt + 1, len(failed)))
            for job in history:                         # members of an unfinished group are replayed as a whole
                for position in left:
                    for member in range(group):
                        shard = episode_dir(root / job['name'], position, member)
                        if shard.is_dir():
                            move_aside(shard, root.parent / '_quarantine' / root.name / job['name'] / shard.name)
            jobs = split_jobs(root, left, 'r%d_' % (attempt + 1))
            log('  %d process(es) exited with an error (SC2 start or connection), %d position(s) unfinished: relaunched as %d process(es) of at most %d' % (
                len(failed), len(left), len(jobs), max(job['count'] for job in jobs)))
    return dog.swept


def verify(root, manifest, group, first, count):
    """Every episode under root is complete, unique and on the manifest's seed; interrupted writes are kept apart."""
    found, stray = {}, []
    for path in sorted(root.rglob('result.json')):
        digits = re.fullmatch(r'(\d{5})_(\d+)', path.parent.name)
        if not digits:
            continue
        key = (int(digits.group(1)), int(digits.group(2)))
        if key in found:
            raise SystemExit('position %d member %d played twice under %s' % (*key, root))
        if not (path.parent / 'episode.npz').is_file():
            raise SystemExit('episode without data: %s' % path.parent)
        found[key] = json.loads(path.read_text())
    for path in sorted(root.rglob('episode.npz')):
        if not path.with_name('result.json').is_file():
            stray.append(path.parent)
    for folder in stray:
        move_aside(folder, root.parent / '_quarantine' / root.name / folder.parent.name / folder.name)
    problems = ['position %d member %d: seed %s is not the manifest\'s %s' % (*key, rec['sc2_seed'], manifest['episodes'][key[0]]['sc2_seed'])
                for key, rec in sorted(found.items()) if rec['sc2_seed'] != manifest['episodes'][key[0]]['sc2_seed']]
    problems += ['position %d member %d: outcome %r' % (*key, rec.get('outcome')) for key, rec in sorted(found.items()) if rec.get('outcome') not in OUTCOMES]
    if len({(rec['initial_state_sha256'], rec['sample_seed']) for rec in found.values()}) != len(found):
        problems.append('duplicate rollout trajectory identity')
    wanted = {(p, m) for p in range(first, first + count) for m in range(group)}
    problems += ['missing position %d member %d' % key for key in sorted(wanted - set(found))]
    return found, problems, stray


def rollout(kind, root, manifest_path, manifest, first, count, group, env, weights, sample_seed=17, arm=None, policy=None):
    """One job over [first, first+count): parallel rl_v4.rollout processes, then verification. With root already
    there (an interrupted driver) every finished episode is kept and only the rest is played."""
    if kind == 'sample':                                # training purpose needs the torch-free launcher of this work order
        argv = [str(orch.NATIVE), str(LAUNCH / 'l8_rlv4_collect.py'), '--race', 'zerg', '--group-size', str(group),
                '--sample-seed', str(sample_seed), '--purpose', 'training']
    else:
        argv = [str(orch.NATIVE), '-m', 'rl_v4.rollout', '--race', 'zerg', '--group-size', '1', '--greedy', '--purpose', 'evaluation']
    if policy:
        argv += ['--latent-policy', policy]

    def make_argv(folder, job):
        return argv + ['--manifest', str(manifest_path), '--start', str(job['first']), '--count', str(job['count']),
                       '--weights', str(weights), '--output', str(folder / job['name'])]

    started, played, swept = time.time(), False, []
    previous = json.loads((root / 'summary.json').read_text()) if (root / 'summary.json').is_file() else {}
    if root.exists():
        done = {p for p in range(first, first + count) if any(finished(folder, p, group) for folder in root.iterdir() if folder.is_dir())}
        missing = [p for p in range(first, first + count) if p not in done]
        if missing:
            played, jobs = True, split_jobs(root, missing, 'u')
            log('%s resume %s: %d of %d positions already finished, the other %d relaunched as %d process(es)' % (kind, root, len(done), count, len(missing), len(jobs)))
            swept = play(root, jobs, make_argv, group, env, arm)
    else:
        root.mkdir(parents=True)
        played = True
        log('%s start %s: positions %d..%d, group %d, %d processes, weights %s%s' % (
            kind, root, first, first + count - 1, group, min(WORKERS, count), Path(weights).name, (', latent %s' % policy) if policy else ''))
        swept = play(root, slices(first, count, WORKERS), make_argv, group, env, arm)
    found, problems, stray = verify(root, manifest, group, first, count)
    games, wins = len(found), sum(rec['outcome'] == 'win' for rec in found.values())
    seconds = round(time.time() - started, 1) if played or not previous else previous['seconds']
    (root / 'summary.json').write_text(json.dumps(dict(
        kind=kind, root=str(root), manifest=str(manifest_path), weights=str(weights), policy=policy, first=first, count=count, group=group,
        games=games, wins=wins, seconds=seconds, quarantined=len(stray), problems=problems,
        outcomes={'%05d_%03d' % key: rec['outcome'] for key, rec in sorted(found.items())},
        latents={'%05d_%03d' % key: rec.get('initial_latent_z', -1) for key, rec in sorted(found.items())}), indent=1) + '\n')
    log('%s done %s: %d games, %d wins, %.0f s, %d quarantined, %d problem(s)' % (kind, root.name, games, wins, seconds, len(stray), len(problems)))
    if swept or problems or games != count * group:
        for line in problems[:10]:
            log('  PROBLEM ' + line)
        raise SystemExit('%s incomplete under %s' % (kind, root))
    return dict(games=games, wins=wins, seconds=seconds)


def train_log(name, gen):
    return TZ / 'logs' / ('l8_%s' % PHASE) / name / ('g%02d_train.log' % gen)


def launch(dog, argv, log_path, env):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists():                              # the log of a training interrupted before its checkpoint
        move_aside(log_path, log_path.with_name(log_path.stem + '.interrupted_%d.log' % int(time.time())))
    return dict(child=dog.spawn(argv, log_path, env), log=log_path, started=time.time(), ok=None)


def wait(run, what, need_metrics=True):
    """Wait for one training run; ok when it exited 0 and, for an optimisation, printed finite epoch rows."""
    code = run['child'].wait()
    rows = [json.loads(line) for line in run['log'].read_text().splitlines() if line.startswith('{')]
    metrics = [row for row in rows if 'value_loss' in row]
    finite = all(math.isfinite(float(value)) for row in metrics for value in row.values() if isinstance(value, (int, float)))
    run.update(code=code, ok=code == 0 and (bool(metrics) or not need_metrics) and finite, metrics=metrics,
               notes=[row['l8_note'] for row in rows if 'l8_note' in row])
    log('%s: exit=%s %s, %d epoch row(s)%s' % (what, code, 'ok' if run['ok'] else 'FAILED', len(metrics), '' if run['ok'] else ' (log: %s)' % run['log']))
    return run['ok']


class Group:
    def __init__(self, name, gens, first, base, gpu, timing, states):
        stem, seed = name.split('_s')
        self.name, self.seed, self.arm = name, int(seed), stem.split('_', 1)[1]
        self.spec = ARM[self.arm]
        self.gens, self.first, self.base, self.gpu, self.timing = gens, first, base, gpu, timing
        self.root = BASE_DIR / name
        self.root.mkdir(parents=True, exist_ok=True)
        self.state = states.setdefault(name, dict(status='running', last_gen=0))
        self.curve = {row['gen']: row for row in map(json.loads, (self.root / 'curve.jsonl').read_text().splitlines())} \
            if (self.root / 'curve.jsonl').is_file() else {}
        self.state['last_gen'] = max([0] + [g for g, row in self.curve.items() if row.get('train')])
        self.training = None

    def halt(self, status, reason, gen):
        self.state.update(status=status, reason=reason)
        log('GROUP %s %s before g%02d: %s' % (status.upper(), self.name, gen, reason))

    def write_curve(self):
        (self.root / 'curve.jsonl').write_text(''.join(json.dumps(self.curve[g]) + '\n' for g in sorted(self.curve)))

    def checkpoint(self, gen):
        """(.pt, .npz) of generation gen; generation 0 is the initial checkpoint (the BC base itself for K=0)."""
        if gen == 0 and self.spec['latents'] == 0:
            return INIT_PT, INIT_NPZ
        return self.root / ('g%02d' % gen) / 'model.pt', self.root / ('g%02d' % gen) / 'model.npz'

    def initialise(self, dog):
        """For K>0 a data-free publication of the conditioned network from the BC base (rl_v4.ppo_train)."""
        if all(p.is_file() for p in self.checkpoint(0)):
            return True
        argv = [str(orch.TRAIN), '-m', 'rl_v4.ppo_train', '--race', 'zerg', '--init-checkpoint', str(INIT_PT), '--num-latents', str(self.spec['latents']),
                '--latent-init-scale', str(self.spec['init_scale']), '--seed', str(self.seed), '--output', str(self.checkpoint(0)[0]), '--device', 'cuda']
        ok = wait(launch(dog, argv, train_log(self.name, 0), child_env(self.gpu)),
                  'init %s (K=%d from the BC base, seed %d)' % (self.name, self.spec['latents'], self.seed), need_metrics=False)
        if not ok or not all(p.is_file() for p in self.checkpoint(0)):
            self.halt('stopped', 'initialisation failed (log %s)' % train_log(self.name, 0), 1)
            return False
        return True

    def collect(self):
        """The training launched earlier, if any: metrics into the curve, its real duration into the time estimate."""
        run = self.training
        if run is None or run['ok'] is not None:
            return run is None or run['ok']
        if not wait(run, 'train %s g%02d' % (self.name, run['gen'])):
            self.halt('stopped', 'training of g%02d failed (exit %s, log %s)' % (run['gen'], run['code'], run['log']), run['gen'] + 1)
            return False
        if not all(p.is_file() for p in self.checkpoint(run['gen'])):
            self.halt('stopped', 'training of g%02d ended without its checkpoint' % run['gen'], run['gen'] + 1)
            return False
        written = os.path.getmtime(self.checkpoint(run['gen'])[0])   # the checkpoint is written at the very end of the run
        key = 'train_s_' + self.arm
        self.timing[key] = (written - run['started']) if run['gen'] == 1 and key not in self.timing.get('measured', []) else \
            .5 * self.timing[key] + .5 * (written - run['started'])
        self.timing.setdefault('measured', []).append(key)
        self.curve[run['gen']]['train'] = dict(seconds=round(written - run['started'], 1), epochs=run['metrics'])
        self.state['last_gen'] = run['gen']
        self.write_curve()
        return True

    def generation(self, dog, gen):
        """Sampling, then the training of one generation (it stays in the background until collect)."""
        marker = STATE / ('ARM_STOP_%s' % self.name)
        if marker.exists():
            self.halt('stopped', 'watchdog marker: ' + marker.read_text().strip(), gen)
            return
        sample_root, (model, model_npz), previous = self.root / ('g%02d' % gen) / 'sample', self.checkpoint(gen), self.checkpoint(gen - 1)
        trained = model.is_file() and model_npz.is_file()
        if not all(p.is_file() for p in previous):
            self.halt('stopped', 'the checkpoint of generation %d is missing' % (gen - 1), gen)
            return
        if not trained and not (sample_root / 'summary.json').is_file():
            progress(phase=PHASE, group=self.name, gen=gen, step='sample')
            try:
                summary = rollout('sample', sample_root, MANIFEST, json.loads(MANIFEST.read_text()), self.first + (gen - 1) * PER_GEN, PER_GEN // self.spec['group'],
                                  self.spec['group'], child_env(), previous[1], sample_seed=self.seed * 100 + gen, arm=self.name, policy=self.spec['policy'])
            except SystemExit as exc:
                self.halt('stopped', 'sampling of g%02d failed (%s)' % (gen, exc), gen)
                return
            key = 'sample_s'
            self.timing[key] = summary['seconds'] if key not in self.timing.get('measured', []) else .5 * self.timing[key] + .5 * summary['seconds']
            self.timing.setdefault('measured', []).append(key)
            self.curve[gen] = dict(gen=gen, first=self.first + (gen - 1) * PER_GEN, games=summary['games'], wins=summary['wins'], sample_s=summary['seconds'], train=None)
        elif gen not in self.curve:                     # an interrupted driver had finished the sampling
            old = json.loads((sample_root / 'summary.json').read_text())
            self.curve[gen] = dict(gen=gen, first=old['first'], games=old['games'], wins=old['wins'], sample_s=old['seconds'], train=None)
        self.write_curve()
        if trained:                                     # an interrupted driver had finished the training
            if self.curve[gen].get('train') is None and train_log(self.name, gen).is_file():
                rows = [row for row in (json.loads(line) for line in train_log(self.name, gen).read_text().splitlines() if line.startswith('{')) if 'value_loss' in row]
                self.curve[gen]['train'] = dict(seconds=None, epochs=rows)
                self.state['last_gen'] = gen
                self.write_curve()
            return
        progress(phase=PHASE, group=self.name, gen=gen, step='train')
        command = [str(orch.TRAIN), str(LAUNCH / 'l8_rlv4_train.py')] if self.spec['latents'] == 0 else [str(orch.TRAIN), '-m', 'rl_v4.ppo_train']
        command += ['--race', 'zerg', '--checkpoint', str(previous[0]), '--shards', str(sample_root), '--output', str(model),
                    '--epochs', '2', '--batch-size', '8', '--lr', '5e-5', '--entropy-coef', '0.005', '--device', 'cuda', '--seed', str(self.seed)]
        if self.base['kl'] > 0:
            command += ['--ref-checkpoint', str(INIT_PT), '--kl-coef', str(self.base['kl'])]
        if self.base['baseline'] > 0:
            command += ['--group-baseline', str(self.base['baseline'])]
        if self.base['hp'] > 0:
            command += ['--terminal-hp-coef', str(self.base['hp'])]
        if self.spec['rnd'] > 0:
            command += ['--rnd-coef', str(self.spec['rnd'])]
        self.training = dict(launch(dog, command, train_log(self.name, gen), child_env(self.gpu)), gen=gen)

    def evaluate(self):
        """Greedy games on z_dev and z_dev2 with the last checkpoint: every fixed z for a latent group."""
        if self.state['status'] != 'running' or self.state['last_gen'] < self.gens:
            return
        weights = self.checkpoint(self.gens)[1]
        for split in ('z_dev', 'z_dev2'):
            for z in (range(self.spec['latents']) if self.spec['latents'] else (None,)):
                tag = '%s%s' % (split, '' if z is None else '/z%d' % z)
                if not may_start(2 * self.timing['eval300_s'], WRAP_UP_S):
                    self.state.setdefault('eval_skipped', []).append(tag)
                    log('EVAL SKIPPED %s %s: time guard' % (self.name, tag))
                    continue
                progress(phase=PHASE, group=self.name, step='eval ' + tag)
                try:
                    seconds = rollout('eval', self.root / ('eval_%s' % split) / ('z%d' % z if z is not None else ''), DEV[split], json.loads(DEV[split].read_text()),
                                      0, EVAL_COUNT, 1, child_env(), weights, arm=self.name, policy=None if z is None else 'fixed:%d' % z)['seconds']
                except SystemExit as exc:
                    self.state.setdefault('eval_failed', []).append(tag)
                    log('EVAL FAILED %s %s: %s' % (self.name, tag, exc))
                    continue
                self.timing['eval300_s'] = seconds * 300 / EVAL_COUNT if 'eval300_s' not in self.timing.get('measured', []) else \
                    .5 * self.timing['eval300_s'] + .5 * seconds * 300 / EVAL_COUNT
                self.timing.setdefault('measured', []).append('eval300_s')
        self.state['status'] = 'done'
        log('GROUP DONE %s: %d generations, evaluated on z_dev and z_dev2%s' % (
            self.name, self.gens, '' if not self.spec['latents'] else ' for z = 0..%d' % (self.spec['latents'] - 1)))


def evaluation_seconds(groups, timing):
    """Greedy games still to come: 2 x 300 per group, with every fixed latent of a latent group."""
    return sum((8 if ARM[g.arm]['latents'] else 2) for g in groups) * timing['eval300_s']


def stage_left(groups, gens, gen, timing):
    """Wall-clock seconds the stage needs from generation gen on: the sampling of every running group (one job at a
    time), the training that the partners' sampling cannot hide, and every evaluation still to come."""
    running = [g for g in groups if g.state['status'] == 'running']
    if not running:
        return 0.
    sampling = len(running) * timing['sample_s']
    training = timing['train_s_' + running[0].arm] if len(running) == 1 else \
        max(0., max(timing['train_s_' + g.arm] for g in running) - sampling)
    return (gens - gen + 1) * (sampling + training) + evaluation_seconds(running, timing)


def run_stage(dog, stage, gens, first, base, gpu, timing, states):
    """One stage: the generations of its groups alternate (each training runs while the other groups sample), then
    the evaluations run in the listed order."""
    groups = []
    for name in stage:
        group = Group(name, gens, first, base, gpu, timing, states)
        (group.root / 'group.json').write_text(json.dumps(dict(
            name=group.name, seed=group.seed, init=str(group.checkpoint(0)[0]), generations=gens, trajectories=PER_GEN, first_position=first,
            common=dict(epochs=2, batch=8, lr=5e-5, entropy=0.005, **base), **group.spec), indent=1))
        if group.initialise(dog):
            groups.append(group)
    log('stage %s: %s' % (' + '.join(stage), ' and '.join(g.name for g in groups) or 'nothing to run'))
    for gen in range(1, gens + 1):
        left = stage_left(groups, gens, gen, timing)
        if not guard(left):
            for group in groups:
                if group.state['status'] == 'running':
                    group.halt('truncated', 'time guard: about %d more minutes needed by this stage' % (left // 60), gen)
            break
        for group in groups:
            if group.state['status'] == 'running' and group.collect():
                group.generation(dog, gen)
    for group in groups:
        group.collect()
        group.write_curve()
    for group in groups:
        group.evaluate()


def main():
    global PER_GEN, EVAL_COUNT, WORKERS, BASE_DIR, LINK
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stages', default=DEFAULT_PLAN, help='semicolon-separated; "+" joins two groups whose generations alternate')
    parser.add_argument('--gens', type=int, default=10)
    parser.add_argument('--first', type=int, default=4000)
    parser.add_argument('--gpu', type=int, default=1)
    parser.add_argument('--kl', type=float, default=0.)
    parser.add_argument('--group-baseline', dest='baseline', type=float, default=.5)
    parser.add_argument('--terminal-hp-coef', dest='hp', type=float, default=0.)
    parser.add_argument('--per-gen', type=int, default=400, help='end-to-end check of this driver only')
    parser.add_argument('--eval-count', type=int, default=300, help='end-to-end check of this driver only')
    parser.add_argument('--workers', type=int, default=20, help='end-to-end check of this driver only')
    parser.add_argument('--base-dir', default='rl_v4/runs/r1_explore', help='relative to the Protoss study; inside rl_v4/ (rl_v4 refuses other places)')
    parser.add_argument('--link', default='zerg_rl/runs/r1_explore', help='relative to tz90_20261129')
    a = parser.parse_args()
    if (STATE / 'STOP').exists():
        raise SystemExit('STOP exists, nothing is started: %s' % (STATE / 'STOP.reason').read_text())
    PER_GEN, EVAL_COUNT, WORKERS = a.per_gen, a.eval_count, a.workers
    BASE_DIR, LINK = S / a.base_dir, TZ / a.link
    real = a.base_dir != 'rl_v4/runs/r1_explore'
    base = dict(kl=a.kl, baseline=a.baseline, hp=a.hp)
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    if not real and not LINK.exists() and not LINK.is_symlink():
        LINK.symlink_to(BASE_DIR, target_is_directory=True)
    a3 = json.loads((STATE / 'a3_timing.json').read_text()) if (STATE / 'a3_timing.json').is_file() else {}
    timing_file = STATE / ('%s_timing%s.json' % (PHASE, '_smoke' if real else ''))
    timing = dict(sample_s=min(a3.get('sample_s', 215.), 400.), train_s_base=60., train_s_rnd=70., train_s_latent4=120., eval300_s=160.)
    if timing_file.is_file():
        timing.update(json.loads(timing_file.read_text()))
    state_file = STATE / ('%s_state%s.json' % (PHASE, '_smoke' if real else ''))
    states = json.loads(state_file.read_text()) if state_file.is_file() else {}
    log('B %s%s: stages %s, %d generations of %d trajectories each from position %d, GPU %d, common base %s' % (
        'smoke ' if real else '', 'resume' if states else 'start', a.stages, a.gens, PER_GEN, a.first, a.gpu, base))
    scale = PER_GEN / 400.

    class Plan:
        """A stage member for the admission estimate, before any of its work exists."""

        def __init__(self, name):
            self.name, self.arm = name, name.split('_', 1)[1].rsplit('_s', 1)[0]

    def needed(these):
        """Wall-clock seconds of a whole stage: the sampling of every group, the training a single group waits for
        between its own generations, and every evaluation."""
        groups = [Plan(name) for name in these]
        sampling = len(groups) * timing['sample_s'] * scale
        training = timing['train_s_' + groups[0].arm] * scale if len(groups) == 1 else \
            max(0., max(timing['train_s_' + g.arm] for g in groups) * scale - sampling)
        return a.gens * (sampling + training) + evaluation_seconds(groups, timing) * EVAL_COUNT / 300.

    with orch.Watchdog() as dog:
        for text in a.stages.split(';'):
            names = text.split('+')
            if all(states.get(name, {}).get('status') == 'done' for name in names):
                log('stage %s already done' % text)
                continue
            stage = [name for name in names if states.get(name, {}).get('status') != 'done']
            while stage and not may_start(needed(stage), FINISH_BY_S):
                dropped = stage.pop()                   # a stage that does not fit is tried without its last groups
                states[dropped] = dict(status='skipped', reason='time guard: %d min needed for %s, %d min left before 7.0 h' % (
                    needed(stage + [dropped]) // 60, ' + '.join(stage + [dropped]), max(0, FINISH_BY_S - elapsed()) // 60))
                log('GROUP SKIPPED %s: %s' % (dropped, states[dropped]['reason']))
            if not stage:
                continue
            run_stage(dog, stage, a.gens, a.first, base, a.gpu, timing, states)
            state_file.write_text(json.dumps(states, indent=1))
    state_file.write_text(json.dumps(states, indent=1))
    timing_file.write_text(json.dumps(timing, indent=1))
    log('B end: %s' % json.dumps({k: (v['status'], v.get('last_gen', 0)) for k, v in states.items()}))
    progress(phase=PHASE, step='finished', groups={k: v['status'] for k, v in states.items()})
    return 0


if __name__ == '__main__':
    sys.exit(main())
