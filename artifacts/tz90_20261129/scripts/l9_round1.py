"""Work order #L-9, phase C: G-8 mechanisms on the real engine, two clean single-factor arms, same start as L-8 Round 1.

  l9_round1.py --stage 1            g8_rnd_rms_s101 + g8_latent4_mi_s101, generations alternating, then evaluations
  l9_round1.py --stage 2            g8_base_s202 + g8_rnd_rms_s202 (the optional two-seed comparison)

Common with L-8 Round 1: initial weights zerg_rl/runs/bc_s3_h128/model_best.pt, z_ppo_train_12k.json from position 4000,
10 generations x 400 trajectories per group, kl 0, group baseline 0.5, lr 5e-5, epochs 2, batch 8, entropy 0.005.
New: sampling goes through G-8's torch-free rl_v4.rollout (no L-8 torch placeholder, no manifest copies per process);
training through rl_v4.ppo_train (K=0 replay tolerance is G-8's explicit default 2e-5).

  g8_rnd_rms_s101     K=0, --rnd-coef 0.05 --rnd-normalizer-mode rms --rnd-decay 0.8 --rnd-lr 5e-5, group-size 2, seed 101
  g8_latent4_mi_s101  K=4, --latent-init-scale 0.25 --mi-coef 0.05 --mi-lr 0.001 --mi-steps 8,
                      --latent-policy round_robin --group-size 4 (100 openings x 4 = 400), seed 101
  g8_base_s202        K=0, nothing else, group-size 2, seed 202
  g8_rnd_rms_s202     as g8_rnd_rms_s101 with seed 202

Only one sampling or evaluation job of this run exists at any moment (SC2 processes are never stacked); each training
runs while the other group samples. A group is evaluated when its 10 generations are done: greedy games on z_dev 300 +
z_dev2 300, a latent group with every fixed z. Nothing new starts once the watchdog's STOP exists unless the whole
stage still fits. Outputs: rl_v4/runs/l9_round1/<group>/ (curve.jsonl, gNN/, eval_*). Resumable.
"""
import argparse
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

TZ = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129')
RS = TZ.parents[1]
S = RS / 'artifacts/protoss95_glm_20261125'
L9 = TZ / 'scripts'
STATE = L9 / 'l9_state'
LOGS = TZ / 'logs/l9_round1'
T0 = int(os.environ.get('L9_T0', 1796644793))
WRAP_UP_S = 7.25 * 3600
MANIFEST = TZ / 'manifests/z_ppo_train_12k.json'
INIT_PT = TZ / 'zerg_rl/runs/bc_s3_h128/model_best.pt'
INIT_NPZ = TZ / 'zerg_rl/runs/bc_s3_h128/model_best.npz'
DEV = {'z_dev': TZ / 'manifests/z_dev.json', 'z_dev2': TZ / 'manifests/z_dev2.json'}
BASE_DIR = S / 'rl_v4/runs/l9_round1'
PER_GEN, GPU = 400, 'cuda:0'
COMMON = ['--epochs', '2', '--batch-size', '8', '--lr', '5e-5', '--entropy-coef', '0.005', '--device', GPU, '--group-baseline', '0.5']
L8_REFERENCE = dict(collection_s_per_game=13.4, manifest_copies_per_job=20, manifest_copy_mb=19.0)
ARM = {
    'base': dict(latents=0, group=2, policy=None, init_scale=0., rnd=None, mi=None),
    'rnd': dict(latents=0, group=2, policy=None, init_scale=0., rnd=['--rnd-coef', '0.05', '--rnd-normalizer-mode', 'rms', '--rnd-decay', '0.8', '--rnd-lr', '5e-5'], mi=None),
    'latent': dict(latents=4, group=4, policy='round_robin', init_scale=0.25, rnd=None, mi=['--mi-coef', '0.05', '--mi-lr', '0.001', '--mi-steps', '8']),
}
STAGES = {'1': ['g8_rnd_rms_s101', 'g8_latent4_mi_s101'], '2': ['g8_base_s202', 'g8_rnd_rms_s202']}
NAMES = {'g8_rnd_rms_s101': ('rnd', 101), 'g8_latent4_mi_s101': ('latent', 101), 'g8_base_s202': ('base', 202), 'g8_rnd_rms_s202': ('rnd', 202)}

spec = importlib.util.spec_from_file_location('l9_eval', L9 / 'l9_eval.py')
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
orch = ev.orch


def elapsed():
    return int(time.time()) - T0


def hhmmss(seconds):
    return '%d:%02d:%02d' % (seconds // 3600, seconds // 60 % 60, seconds % 60)


def log(message):
    line = '%s +%s %s' % (time.strftime('%T'), hhmmss(elapsed()), message)
    print(line, flush=True)
    with (TZ / 'logs/l9_round1_driver.log').open('a') as handle:
        handle.write(line + '\n')


def directory_size(path):
    return sum(p.stat().st_size for p in Path(path).rglob('*') if p.is_file())


def rl_v4_digest():
    """Hash of rl_v4/*.py and rl_v4/schedules/*.json: shows whether the sampling/training code stayed the same
    while the stage ran (another agent edits rl_v4 on this machine; a change is reported, never undone)."""
    import hashlib
    digest = hashlib.sha256()
    for path in sorted(list((S / 'rl_v4').glob('*.py')) + list((S / 'rl_v4/schedules').glob('*.json'))):
        digest.update(path.name.encode() + b'\0' + path.read_bytes() + b'\0')
    return digest.hexdigest()[:16]


def finished(folder, position, group):
    return all((ev.episode_dir('zerg', folder, position, m) / 'result.json').is_file() and
               (ev.episode_dir('zerg', folder, position, m) / 'episode.npz').is_file() for m in range(group))


def verify_group(root, manifest, group, first, count):
    """Every (position, member) of the block is present exactly once with the manifest's seed."""
    import re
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
        ev.move_aside(folder, root.parent / '_quarantine' / root.name / folder.parent.name / folder.name)
    problems = ['position %d member %d: seed %s is not the manifest\'s %s' % (*key, rec['sc2_seed'], manifest['episodes'][key[0]]['sc2_seed'])
                for key, rec in sorted(found.items()) if rec['sc2_seed'] != manifest['episodes'][key[0]]['sc2_seed']]
    wanted = {(p, m) for p in range(first, first + count) for m in range(group)}
    problems += ['missing position %d member %d' % key for key in sorted(wanted - set(found))]
    problems += ['outside the block: position %d member %d' % key for key in sorted(set(found) - wanted)]
    return found, problems, stray


def play_group(root, jobs, make_argv, group):
    """Run the jobs; the positions a failed process left are relaunched over several fresh processes."""
    history = []
    with orch.Watchdog() as dog:
        for attempt in range(4):
            for job in jobs:
                dog.spawn(make_argv(root, job), root / (job['name'] + '.log'), ev.child_env())
            history += jobs
            dog.wait_all()
            left = sorted({p for job in history for p in range(job['first'], job['first'] + job['count'])
                           if not any(finished(root / done['name'], p, group) for done in history)})
            if not left:
                break
            failed = [child for child in dog.children if child.returncode != 0]
            if attempt == 3 or not failed:
                raise SystemExit('%d positions still unfinished under %s after %d attempts (%d failed processes)' % (len(left), root, attempt + 1, len(failed)))
            for job in history:                         # members of an unfinished group are replayed as a whole
                for position in left:
                    for member in range(group):
                        shard = ev.episode_dir('zerg', root / job['name'], position, member)
                        if shard.is_dir():
                            ev.move_aside(shard, root.parent / '_quarantine' / root.name / job['name'] / shard.name)
            jobs = ev.split_jobs(root, left)
            log('  %d process(es) exited with an error (SC2 start or connection), %d position(s) unfinished: relaunched as %d process(es)' % (len(failed), len(left), len(jobs)))
    return dog.swept


def may_start(seconds):
    marker = STATE / 'STOP'
    if not marker.exists():
        return True
    return 'time guard' in (STATE / 'STOP.reason').read_text() and elapsed() + seconds <= WRAP_UP_S


def arm_stopped(name):
    marker = STATE / ('ARM_STOP_%s' % name)
    return marker.read_text().strip() if marker.exists() else None


def train_log(name, gen):
    return LOGS / name / ('g%02d_train.log' % gen)


class Group:
    def __init__(self, name, gens, first, timing, states):
        kind, self.seed = NAMES[name]
        self.name, self.spec, self.kind = name, ARM[kind], kind
        self.gens, self.first, self.timing = gens, first, timing
        self.root = BASE_DIR / name
        self.root.mkdir(parents=True, exist_ok=True)
        self.state = states.setdefault(name, dict(status='running', last_gen=0))
        self.curve = {row['gen']: row for row in map(json.loads, (self.root / 'curve.jsonl').read_text().splitlines())} \
            if (self.root / 'curve.jsonl').is_file() else {}
        self.state['last_gen'] = max([0] + [g for g, row in self.curve.items() if row.get('train')])
        self.training = None
        (self.root / 'group.json').write_text(json.dumps(dict(
            name=name, seed=self.seed, init=str(self.checkpoint(0)[0]), generations=gens, trajectories=PER_GEN, first_position=first,
            latents=self.spec['latents'], common=COMMON[1:], rnd=self.spec['rnd'], mi=self.spec['mi'], latent_init_scale=self.spec['init_scale']), indent=1))

    def checkpoint(self, gen):
        if gen == 0 and self.spec['latents'] == 0:
            return INIT_PT, INIT_NPZ
        return self.root / ('g%02d' % gen) / 'model.pt', self.root / ('g%02d' % gen) / 'model.npz'

    def halt(self, status, reason, gen):
        self.state.update(status=status, reason=reason)
        log('GROUP %s %s before g%02d: %s' % (status.upper(), self.name, gen, reason))

    def write_curve(self):
        (self.root / 'curve.jsonl').write_text(''.join(json.dumps(self.curve[g]) + '\n' for g in sorted(self.curve)))

    def initialise(self, dog):
        if all(p.is_file() for p in self.checkpoint(0)):
            return True
        argv = [str(orch.TRAIN), '-m', 'rl_v4.ppo_train', '--race', 'zerg', '--init-checkpoint', str(INIT_PT), '--num-latents', str(self.spec['latents']),
                '--latent-init-scale', str(self.spec['init_scale']), '--seed', str(self.seed), '--output', str(self.checkpoint(0)[0]), '--device', GPU]
        run = dict(child=None, gen=0, output=self.checkpoint(0)[0], log=train_log(self.name, 0), started=time.time(), ok=None)
        run['log'].parent.mkdir(parents=True, exist_ok=True)
        run['child'] = dog.spawn(argv, run['log'], ev.child_env())
        code = run['child'].wait()
        ok = code == 0 and all(p.is_file() for p in self.checkpoint(0))
        log('init %s (K=%d from the BC base, seed %d): exit=%s %s' % (self.name, self.spec['latents'], self.seed, code, 'ok' if ok else 'FAILED'))
        if not ok:
            self.halt('stopped', 'initialisation failed (log %s)' % run['log'], 1)
        return ok

    def collect(self):
        """Wait for the training launched earlier: metrics into the curve, real duration and collection facts recorded."""
        run = self.training
        if run is None or run['ok'] is not None:
            return run is None or run['ok']
        code = run['child'].wait()
        rows = [json.loads(line) for line in run['log'].read_text().splitlines() if line.startswith('{')]
        metrics = [row for row in rows if 'value_loss' in row]
        finite = all(math.isfinite(float(v)) for row in metrics for v in row.values() if isinstance(v, (int, float)))
        run.update(code=code, ok=code == 0 and bool(metrics) and finite, metrics=metrics)
        log('train %s g%02d: exit=%s %s, %d epoch row(s)%s' % (self.name, run['gen'], code, 'ok' if run['ok'] else 'FAILED', len(metrics),
                                                         '' if run['ok'] else ' (log %s)' % run['log']))
        if not run['ok'] or not all(p.is_file() for p in self.checkpoint(run['gen'])):
            self.halt('stopped', 'training of g%02d failed (exit %s, log %s)' % (run['gen'], code, run['log']), run['gen'] + 1)
            return False
        written = os.path.getmtime(self.checkpoint(run['gen'])[0])
        seconds = round(written - run['started'], 1)
        key = 'train_s_' + self.kind
        self.timing[key] = seconds if key not in self.timing.setdefault('measured', []) else .5 * self.timing[key] + .5 * seconds
        self.timing['measured'].append(key)
        self.curve[run['gen']]['train'] = dict(seconds=seconds, epochs=metrics)
        self.state['last_gen'] = run['gen']
        self.write_curve()
        return True

    def generation(self, dog, gen):
        marker = arm_stopped(self.name)
        if marker:
            self.halt('stopped', 'watchdog marker: ' + marker, gen)
            return
        sample_root, (model, model_npz), previous = self.root / ('g%02d' % gen) / 'sample', self.checkpoint(gen), self.checkpoint(gen - 1)
        trained = model.is_file() and model_npz.is_file()
        if not all(p.is_file() for p in previous):
            self.halt('stopped', 'the checkpoint of generation %d is missing' % (gen - 1), gen)
            return
        if not trained and not (sample_root / 'summary.json').is_file():
            first, count = self.first + (gen - 1) * PER_GEN, PER_GEN // self.spec['group']
            started = time.time()
            if sample_root.exists():
                done = {p for p in range(first, first + count) if any(finished(folder, p, self.spec['group']) for folder in sample_root.iterdir() if folder.is_dir())}
            else:
                sample_root.mkdir(parents=True)
                done = set()
            missing = [p for p in range(first, first + count) if p not in done]
            swept = []
            if missing:
                jobs = ev.slices(missing[0], len(missing), ev.WORKERS) if not done else ev.split_jobs(sample_root, missing)
                argv = [str(orch.NATIVE), '-m', 'rl_v4.rollout', '--race', 'zerg', '--group-size', str(self.spec['group']),
                        '--sample-seed', str(self.seed * 100 + gen), '--purpose', 'training'] + (['--latent-policy', self.spec['policy']] if self.spec['policy'] else [])
                make_argv = lambda folder, job: argv + ['--manifest', str(MANIFEST), '--start', str(job['first']), '--count', str(job['count']),   # noqa: E731
                                                       '--weights', str(previous[1]), '--output', str(folder / job['name'])]
                log('sample %s g%02d: positions %d..%d, group %d, %d process(es), weights %s%s' % (
                    self.name, gen, missing[0], missing[-1], self.spec['group'], len(jobs), previous[1].name, (', latent %s' % self.spec['policy']) if self.spec['policy'] else ''))
                swept = play_group(sample_root, jobs, make_argv, self.spec['group'])
            found, problems, stray = verify_group(sample_root, json.loads(MANIFEST.read_text()), self.spec['group'], first, count)
            games, wins, seconds = len(found), sum(r.get('outcome') == 'win' for r in found.values()), round(time.time() - started, 1)
            copies, refs = list(sample_root.glob('*/manifest.json')), list(sample_root.glob('manifest_ref.json'))
            summary = dict(games=games, wins=wins, seconds=seconds, played=bool(missing), problems=problems, quarantined=len(stray), swept=swept,
                           s_per_game=round(seconds * ev.WORKERS / max(1, games), 2) if missing else None,
                           bytes_per_game=round(directory_size(sample_root) / max(1, games)), manifest_copies=len(copies), manifest_refs=len(refs),
                           manifest_copy_bytes=sum(p.stat().st_size for p in copies), latents={'%05d_%03d' % key: rec.get('initial_latent_z', -1) for key, rec in sorted(found.items())})
            (sample_root / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
            log('sample %s g%02d done: %d games, %d wins, %.0f s (%.1f s per game per process; L-8 %s), %.1f KB per game, manifest copies %d (L-8 %d x %.0f MB), ref %d' % (
                self.name, gen, games, wins, seconds, summary['s_per_game'] or 0, L8_REFERENCE['collection_s_per_game'], summary['bytes_per_game'] / 1024,
                len(copies), L8_REFERENCE['manifest_copies_per_job'], L8_REFERENCE['manifest_copy_mb'], len(refs)))
            if problems or swept or games != PER_GEN:
                for line in problems[:10]:
                    log('  PROBLEM ' + line)
                self.halt('stopped', 'sampling of g%02d incomplete' % gen, gen)
                return
            if missing:
                self.timing['sample_s'] = summary['seconds'] if 'sample_s' not in self.timing['measured'] else .5 * self.timing['sample_s'] + .5 * summary['seconds']
                self.timing['measured'].append('sample_s')
            self.curve[gen] = dict(gen=gen, first=first, games=games, wins=wins, sample_s=seconds, s_per_game=summary['s_per_game'],
                                  bytes_per_game=summary['bytes_per_game'], manifest_copies=len(copies), train=None, rl_v4=rl_v4_digest())
        elif gen not in self.curve:
            old = json.loads((sample_root / 'summary.json').read_text())
            self.curve[gen] = dict(gen=gen, first=self.first + (gen - 1) * PER_GEN, games=old['games'], wins=old['wins'], sample_s=old.get('seconds'),
                                  s_per_game=old.get('s_per_game'), bytes_per_game=old.get('bytes_per_game'), manifest_copies=old.get('manifest_copies'), train=None)
        self.write_curve()
        if trained:
            if self.curve[gen].get('train') is None and train_log(self.name, gen).is_file():
                rows = [row for row in (json.loads(line) for line in train_log(self.name, gen).read_text().splitlines() if line.startswith('{')) if 'value_loss' in row]
                self.curve[gen]['train'] = dict(seconds=None, epochs=rows)
                self.state['last_gen'] = gen
                self.write_curve()
            return
        argv = [str(orch.TRAIN), '-m', 'rl_v4.ppo_train', '--race', 'zerg', '--checkpoint', str(previous[0]), '--shards', str(sample_root), '--output', str(model),
                '--seed', str(self.seed)] + COMMON + (self.spec['rnd'] or []) + (self.spec['mi'] or [])
        path = train_log(self.name, gen)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            ev.move_aside(path, path.with_name(path.stem + '.interrupted_%d.log' % int(time.time())))
        self.training = dict(child=dog.spawn(argv, path, ev.child_env()), gen=gen, output=model, log=path, started=time.time(), ok=None)

    def evaluate(self):
        if self.state['status'] != 'running' or self.state['last_gen'] < self.gens:
            return
        weights = self.checkpoint(self.gens)[1]
        for split in ('z_dev', 'z_dev2'):
            for z in (range(self.spec['latents']) if self.spec['latents'] else (None,)):
                target = self.root / ('eval_%s' % split) / ('z%d' % z if z is not None else '')
                tag = '%s%s' % (split, '' if z is None else '/z%d' % z)
                if not may_start(2 * self.timing['eval300_s']):
                    self.state.setdefault('eval_skipped', []).append(tag)
                    log('EVAL SKIPPED %s %s: time guard' % (self.name, tag))
                    continue
                started = time.time()
                if target.exists():
                    done = {p for p in range(300) if any(ev.finished('zerg', folder, p) for folder in target.iterdir() if folder.is_dir())}
                    missing = [p for p in range(300) if p not in done]
                else:
                    target.mkdir(parents=True)
                    missing = list(range(300))
                swept = []
                if missing:
                    jobs = ev.split_jobs(target, missing) if any(target.iterdir()) else ev.slices(0, 300, ev.WORKERS)
                    make_argv = lambda folder, job: [str(orch.NATIVE), '-m', 'rl_v4.rollout', '--race', 'zerg', '--group-size', '1', '--greedy', '--purpose', 'evaluation'] + (   # noqa: E731
                        ['--latent-policy', 'fixed:%d' % z] if z is not None else []) + ['--manifest', str(DEV[split]), '--start', str(job['first']), '--count', str(job['count']), '--weights', str(weights), '--output', str(folder / job['name'])]
                    log('eval %s %s: %d games, %d process(es)' % (self.name, tag, len(missing), len(jobs)))
                    swept = ev.play('zerg', target, jobs, make_argv)
                found, problems, stray = ev.verify('zerg', target, json.loads(DEV[split].read_text()), 0, 300)
                games, wins, seconds = len(found), sum(r.get('outcome') == 'win' for r in found.values()), round(time.time() - started, 1)
                (target / 'summary.json').write_text(json.dumps(dict(kind='eval', games=games, wins=wins, seconds=seconds, problems=problems, swept=swept,
                                                                     outcomes={str(p): r.get('outcome') for p, r in sorted(found.items())}), indent=1) + '\n')
                log('eval %s %s done: %d games, %d wins, %.0f s%s' % (self.name, tag, games, wins, seconds, '' if not problems else ' PROBLEMS %s' % problems[:3]))
                if problems or swept or games != 300:
                    self.state.setdefault('eval_failed', []).append(tag)
                elif seconds > 30:
                    self.timing['eval300_s'] = seconds if 'eval300_s' not in self.timing['measured'] else .5 * self.timing['eval300_s'] + .5 * seconds
                    self.timing['measured'].append('eval300_s')
        self.state['status'] = 'done'
        log('GROUP DONE %s: %d generations, evaluated on z_dev and z_dev2%s' % (self.name, self.gens, '' if not self.spec['latents'] else ' for z = 0..%d' % (self.spec['latents'] - 1)))


def run_stage(dog, names, gens, first, timing, states):
    groups = []
    for name in names:
        group = Group(name, gens, first, timing, states)
        if group.state['status'] in ('done', 'skipped', 'stopped', 'truncated') and group.state['status'] != 'running':
            if group.state['status'] == 'done':
                groups.append(group)          # only its evaluations may be missing
            elif group.state['status'] in ('stopped', 'truncated'):
                continue
            else:
                continue
        if group.initialise(dog):
            groups.append(group)
    log('stage: %s' % ' + '.join(g.name for g in groups))
    for gen in range(1, gens + 1):
        running = [g for g in groups if g.state['status'] == 'running']
        train_max = max((timing['train_s_' + g.kind] for g in running), default=0.)      # no group left running: nothing more to start
        left = (gens - gen + 1) * (len(running) * timing['sample_s'] + max(0., train_max - len(running) * timing['sample_s'])) \
            + sum((8 if g.spec['latents'] else 2) * timing['eval300_s'] for g in running)
        if running and not may_start(left):
            for g in running:
                g.halt('truncated', 'time guard: about %d more minutes needed by this stage' % (left // 60), gen)
            break
        for group in groups:
            if group.state['status'] == 'running' and group.collect():
                group.generation(dog, gen)
    for group in groups:
        group.collect()
        group.write_curve()
    for group in groups:
        group.evaluate()
        (STATE / 'round1_timing.json').write_text(json.dumps(timing, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stage', required=True, choices=('1', '2'))
    parser.add_argument('--gens', type=int, default=10)
    parser.add_argument('--first', type=int, default=4000)
    a = parser.parse_args()
    if (STATE / 'STOP').exists() and 'time guard' not in (STATE / 'STOP.reason').read_text():
        raise SystemExit('STOP exists, nothing is started: %s' % (STATE / 'STOP.reason').read_text())
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    timing_file = STATE / 'round1_timing.json'
    timing = dict(sample_s=215., train_s_base=30., train_s_rnd=40., train_s_latent=90., eval300_s=180., measured=[])
    if timing_file.is_file():
        timing.update(json.loads(timing_file.read_text()))
    state_file = STATE / 'round1_state.json'
    states = json.loads(state_file.read_text()) if state_file.is_file() else {}
    code_start = rl_v4_digest()
    log('stage %s %s: groups %s, %d generations of %d trajectories each from position %d, GPU %s, rl_v4 sources %s' % (
        a.stage, 'resume' if states else 'start', STAGES[a.stage], a.gens, PER_GEN, a.first, GPU, code_start))
    with orch.Watchdog() as dog:
        run_stage(dog, STAGES[a.stage], a.gens, a.first, timing, states)
    state_file.write_text(json.dumps(states, indent=1))
    timing_file.write_text(json.dumps(timing, indent=1))
    code_end = rl_v4_digest()
    code_file = STATE / 'round1_code.json'
    code = json.loads(code_file.read_text()) if code_file.is_file() else {}
    code['stage%s' % a.stage] = dict(start=code_start, end=code_end, changed=code_start != code_end, time=time.strftime('%F %T'))
    code_file.write_text(json.dumps(code, indent=1))
    log('stage %s end: %s; rl_v4 sources %s%s' % (a.stage, json.dumps({k: (v['status'], v.get('last_gen', 0)) for k, v in states.items()}),
                                                 code_end, '' if code_start == code_end else ' CHANGED during the stage (was %s)' % code_start))
    return 0


if __name__ == '__main__':
    sys.exit(main())
