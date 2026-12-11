"""Work order #L-8: Zerg PPO generations through the existing zerg_rl.rollout / zerg_rl.ppo_train command lines.

  l8_zppo.py smoke                                   2 openings x 2 members, one training run, one greedy evaluation
  l8_zppo.py a3  [--arms a,b,..] [--gens 8] [--gpu 1] [--first 0] [--eval-gens 4,8]
  l8_zppo.py continue --arm NAME --from 9 --to 24 [--gpu 1] [--eval-every 8]

One generation of one arm is 400 trajectories on one block of the training manifest (group-size 1: 400 openings;
group-size 2: the first 200 openings, two members each), sampled by 20 independent zerg_rl.rollout processes, then one
zerg_rl.ppo_train run on a single GPU. Only one sampling or evaluation job of this run exists at any moment (the SC2
processes are never stacked); while an arm trains on the GPU, the next arm samples, so the training time is hidden.
Every arm of a phase uses the same opening block in the same generation and the same sampling seeds.

Nothing under zerg_rl/, rl_v3/ or rl_v4/ is changed. The process control is the one of trials/rlv3_orchestrator.py
(orch.Watchdog: every child is a session leader with PR_SET_PDEATHSIG, and only SC2 processes of this run's own
process groups are ever terminated). The relaunch of a failed process's positions is this file's own: they are split
over several fresh directories so that no process gets more than a twentieth of them (SC2 fails to start about once in
a hundred launches; one serial catch-up process would add minutes to every job).

Resumable: a stopped driver can be started again with the same command. Finished episodes, checkpoints and
evaluations are kept and verified; only what is missing is played or trained.

Guards (beside scripts/l8_watchdog.py): a step is not started once STOP exists (6.5 h) unless the running arm still
fits before 7.25 h; an arm whose sampling or training failed, or whose ARM_STOP marker exists (NaN / illegal action),
is stopped where it is and recorded. The curve of every arm is <arm>/curve.jsonl.
"""
import argparse
import importlib.util
import json
import math
import re
import shlex
import sys
import time
from pathlib import Path

TZ = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129')
RS = TZ.parents[1]
S = RS / 'artifacts/protoss95_glm_20261125'
STATE = TZ / 'scripts/l8_state'
T0 = 1796535960                                   # 2026-12-06 13:46:00
NO_NEW_ARM_S, FINISH_BY_S, WRAP_UP_S = 6.5 * 3600, 7.0 * 3600, 7.25 * 3600
MANIFEST = TZ / 'manifests/z_ppo_train_12k.json'
INIT_PT = TZ / 'zerg_rl/runs/bc_s3_h128/model_best.pt'
INIT_NPZ = TZ / 'zerg_rl/runs/bc_s3_h128/model_best.npz'
EXPERT = 'z_v2:base=hybrid_open,fm=on'             # zerg_rl.rollout's default base proposer: the protocol of the 164/300 BC evaluation
DEV = {'z_dev': TZ / 'manifests/z_dev.json', 'z_dev2': TZ / 'manifests/z_dev2.json'}
PER_GEN, WORKERS = 400, 20
OUTCOMES = ('win', 'loss', 'draw', 'tie')
ARM = {                                            # task A3: four arms, one initial checkpoint, one budget
    'z0_kl05': dict(group=1, kl=0.05, baseline=0., hp=0.),
    'z0_kl005': dict(group=1, kl=0.005, baseline=0., hp=0.),
    'z0_free': dict(group=2, kl=0., baseline=0.5, hp=0.),
    'z0_free_hp': dict(group=2, kl=0., baseline=0.5, hp=0.05),
}

spec = importlib.util.spec_from_file_location('rlv3_orchestrator', S / 'trials/rlv3_orchestrator.py')
orch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(orch)


def elapsed():
    return int(time.time()) - T0


def hhmmss(seconds):
    return '%d:%02d:%02d' % (seconds // 3600, seconds // 60 % 60, seconds % 60)


def log(phase, message):
    line = '%s +%s %s' % (time.strftime('%T'), hhmmss(elapsed()), message)
    print(line, flush=True)
    with (TZ / 'logs' / ('l8_%s_driver.log' % phase)).open('a') as handle:
        handle.write(line + '\n')


def progress(**fields):
    path = STATE / 'progress.json'
    state = json.loads(path.read_text()) if path.is_file() else {}
    state.update(fields, time=time.strftime('%T'), elapsed_s=elapsed())
    path.write_text(json.dumps(state, indent=1))


def child_env(gpu=None):
    env = orch.child_env(gpu)
    for key in ('TMPDIR', 'TMP', 'TEMP'):              # the frozen configure_runtime() pins its own .tmp_rlv3 anyway
        env[key] = str(RS / '.tmp_l8')
    return env


def guard(seconds):
    """May a step of about this length start now? False once STOP exists, unless the running arm still fits."""
    if not (STATE / 'STOP').exists():
        return True
    return 'time guard' in (STATE / 'STOP.reason').read_text() and elapsed() + seconds <= WRAP_UP_S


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
    return folder / ('%05d_%d' % (position, member))


def finished(folder, position, group):
    return all((episode_dir(folder, position, m) / 'result.json').is_file() and (episode_dir(folder, position, m) / 'episode.npz').is_file()
               for m in range(group))


def fresh_name(root, base):
    name, k = base, 1
    while (root / name).exists() or (root / (name + '.log')).exists():
        name, k = '%s_%d' % (base, k), k + 1
    return name


def split_jobs(root, positions, tag):
    """One process per contiguous run of positions; none gets more than a twentieth of the list."""
    limit = max(1, -(-len(positions) // WORKERS))
    jobs = []
    for first, count in orch.runs(positions):
        for start in range(first, first + count, limit):
            jobs.append(dict(first=start, count=min(limit, first + count - start), name=fresh_name(root, '%s%02d' % (tag, len(jobs)))))
    return jobs


def move_aside(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    source.rename(target)


def play(root, jobs, make_argv, group, env, phase, arm=None, retries=3):
    """Run the jobs. A process that exits non-zero (an SC2 start or connection failure, about one launch in a hundred)
    leaves positions unfinished; they are relaunched in fresh directories, split over several processes."""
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
            marker = STATE / ('ARM_STOP_%s' % arm) if arm else None
            if attempt == retries or not failed or (marker is not None and marker.exists()):
                raise SystemExit('%d positions still unfinished under %s after %d attempt(s), %d failed process(es)' % (len(left), root, attempt + 1, len(failed)))
            for job in history:                         # members of an unfinished group are replayed as a whole
                for position in left:
                    for member in range(group):
                        shard = episode_dir(root / job['name'], position, member)
                        if shard.is_dir():
                            move_aside(shard, root.parent / '_quarantine' / root.name / job['name'] / shard.name)
            jobs = split_jobs(root, left, 'r%d_' % (attempt + 1))
            log(phase, '  %d process(es) exited with an error (SC2 start or connection), %d position(s) unfinished: relaunched as %d process(es) of at most %d' % (
                len(failed), len(left), len(jobs), max(job['count'] for job in jobs)))
    return history, dog.swept


def verify(root, manifest, group, first, count):
    """Every episode under root is complete and unique and on the manifest's seed; interrupted writes are kept apart."""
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
    for folder in stray:                                # an interrupted write of this very run: moved aside, not deleted
        move_aside(folder, root.parent / '_quarantine' / root.name / folder.parent.name / folder.name)
    problems = ['position %d member %d: seed %s is not the manifest\'s %s' % (*key, rec['sc2_seed'], manifest['episodes'][key[0]]['sc2_seed'])
                for key, rec in sorted(found.items()) if rec['sc2_seed'] != manifest['episodes'][key[0]]['sc2_seed']]
    problems += ['position %d member %d: outcome %r' % (*key, rec.get('outcome')) for key, rec in sorted(found.items()) if rec.get('outcome') not in OUTCOMES]
    if len({(rec['initial_state_sha256'], rec['sample_seed']) for rec in found.values()}) != len(found):
        problems.append('duplicate rollout trajectory identity')
    wanted = {(p, m) for p in range(first, first + count) for m in range(group)}
    problems += ['missing position %d member %d' % key for key in sorted(wanted - set(found))]
    return found, problems, stray


def rollout(kind, root, manifest_path, manifest, first, count, group, workers, env, weights=None, sample_seed=17, phase='shared', arm=None):
    """One sampling or evaluation job over [first, first+count): W parallel zerg_rl.rollout processes, then verification.
    When root exists already (an interrupted driver) every finished episode is kept and only the rest is played."""
    template = ('-m artifacts.tz90_20261129.zerg_rl.rollout --manifest %s --start {first} --count {count} --group-size %d '
                '--sample-seed %d --expert %s --weights %s' % (shlex.quote(str(manifest_path)), group, sample_seed, shlex.quote(EXPERT), shlex.quote(str(weights))))
    template += ' --mode full_team --purpose training --output {output}' if kind == 'sample' else ' --mode full_team --greedy --purpose evaluation --output {output}'
    make_argv = lambda folder, job: [orch.NATIVE, *shlex.split(template.format(first=job['first'], count=job['count'], output=folder / job['name']))]   # noqa: E731
    started, played = time.time(), False
    previous = json.loads((root / 'summary.json').read_text()) if (root / 'summary.json').is_file() else {}
    if root.exists():
        done = {p for p in range(first, first + count) if any(finished(folder, p, group) for folder in root.iterdir() if folder.is_dir())}
        missing = [p for p in range(first, first + count) if p not in done]
        if not missing:
            history, swept = [], []
        else:
            played = True
            jobs = split_jobs(root, missing, 'u')
            log(phase, '%s resume %s: %d of %d positions already finished, the other %d relaunched as %d process(es)' % (kind, root, len(done), count, len(missing), len(jobs)))
            history, swept = play(root, jobs, make_argv, group, env, phase, arm)
    else:
        played = True
        root.mkdir(parents=True)
        log(phase, '%s start %s: positions %d..%d, group %d, %d processes, weights %s' % (
            kind, root, first, first + count - 1, group, workers, Path(weights).name if weights else '-'))
        history, swept = play(root, slices(first, count, workers), make_argv, group, env, phase, arm)
    found, problems, stray = verify(root, manifest, group, first, count)
    games, wins = len(found), sum(rec['outcome'] == 'win' for rec in found.values())
    seconds = round(time.time() - started, 1) if played or not previous else previous['seconds']
    summary = dict(kind=kind, root=str(root), manifest=str(manifest_path), weights=None if weights is None else str(weights), first=first, count=count,
                   group=group, games=games, wins=wins, seconds=seconds, swept_sc2=swept, quarantined=len(stray), problems=problems,
                   outcomes={'%05d_%d' % key: rec['outcome'] for key, rec in sorted(found.items())})
    (root / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    log(phase, '%s done %s: %d games, %d wins, %.0f s, SC2 swept %s, %d quarantined, %d problem(s)' % (
        kind, root.name, games, wins, seconds, swept, len(stray), len(problems)))
    if swept or problems or games != count * group:
        for line in problems[:10]:
            log(phase, '  PROBLEM ' + line)
        raise SystemExit('%s incomplete under %s' % (kind, root))
    return summary


def train_argv(checkpoint, shards, output, spec, seed):
    argv = [str(orch.TRAIN), '-m', 'artifacts.tz90_20261129.zerg_rl.ppo_train', '--race', 'zerg',
            '--checkpoint', str(checkpoint), '--shards', str(shards), '--output', str(output),
            '--epochs', '2', '--batch-size', '8', '--lr', '5e-5', '--entropy-coef', '0.005', '--device', 'cuda', '--seed', str(seed)]
    if spec.get('kl', 0.) > 0.:
        argv += ['--ref-checkpoint', str(INIT_PT), '--kl-coef', str(spec['kl'])]
    if spec.get('baseline', 0.) > 0.:
        argv += ['--group-baseline', str(spec['baseline'])]
    if spec.get('hp', 0.) > 0.:
        argv += ['--terminal-hp-coef', str(spec['hp'])]
    return argv


def train_log(phase, arm_dir, gen):
    return TZ / 'logs' / ('l8_%s' % phase) / arm_dir.name / ('g%02d_train.log' % gen)


def launch_train(dog, arm_dir, gen, checkpoint, spec, seed, gpu, phase):
    run = dict(child=None, gen=gen, output=arm_dir / ('g%02d' % gen) / 'model.pt', log=train_log(phase, arm_dir, gen), started=time.time(), ok=None)
    run['log'].parent.mkdir(parents=True, exist_ok=True)
    if run['log'].exists():                            # the log of a training that was interrupted before its checkpoint
        move_aside(run['log'], run['log'].with_name(run['log'].stem + '.interrupted_%d.log' % int(time.time())))
    run['child'] = dog.spawn(train_argv(checkpoint, arm_dir / ('g%02d' % gen) / 'sample', run['output'], spec, seed), run['log'], child_env(gpu))
    return run


def finish_train(run, phase):
    """Wait for one training run; True when its checkpoint exists and every metric is finite."""
    code = run['child'].wait()
    rows = [json.loads(line) for line in run['log'].read_text().splitlines() if line.startswith('{')]
    metrics = [row for row in rows if 'value_loss' in row]
    finite = all(math.isfinite(float(value)) for row in metrics for value in row.values() if isinstance(value, (int, float)))
    ok = code == 0 and run['output'].is_file() and run['output'].with_suffix('.npz').is_file() and bool(metrics) and finite
    run.update(code=code, seconds=round(time.time() - run['started'], 1), ok=ok, metrics=metrics)
    log(phase, 'train %s g%02d: exit=%s %s, %.0f s, %d epoch row(s)%s' % (
        run['output'].parent.parent.name, run['gen'], code, 'ok' if ok else 'FAILED', run['seconds'], len(metrics), '' if ok else ' (log: %s)' % run['log']))
    return ok


def metrics_of(log_path):
    return [row for row in (json.loads(line) for line in log_path.read_text().splitlines() if line.startswith('{')) if 'value_loss' in row]


def arm_stop_marker(name):
    marker = STATE / ('ARM_STOP_%s' % name)
    return marker.read_text().strip() if marker.exists() else None


def run_arm_generations(arms, phase, first_position, gens_from, gens_to, gpu, sample_base, train_seed, eval_gens, dog):
    """The interleaved loop of one phase. arms: [(name, spec, arm_dir, init_pt, init_npz)]."""
    training, curve, state = {}, {}, {}
    for name, spec, arm_dir, *_ in arms:
        state[name] = dict(status='running', last_gen=gens_from - 1)
        if (arm_dir / 'curve.jsonl').is_file():            # the rows of an earlier (interrupted) driver
            curve[name] = {row['gen']: row for row in map(json.loads, (arm_dir / 'curve.jsonl').read_text().splitlines())}
            for gen, row in curve[name].items():
                if row.get('train'):
                    state[name]['last_gen'] = max(state[name]['last_gen'], gen)
    timing = STATE / ('%s_timing.json' % phase)
    known = json.loads(timing.read_text()) if timing.is_file() else dict(sample_s=200., train_s=20., eval300_s=150.)
    stopped = set()

    def checkpoint_of(entry, previous):
        """(.pt to continue, .npz that sampled) of generation `previous`; the generation before the first is the initial checkpoint."""
        if previous == gens_from - 1:
            return entry[3], entry[4]
        return entry[2] / ('g%02d' % previous) / 'model.pt', entry[2] / ('g%02d' % previous) / 'model.npz'

    def write_curve(entry):
        name = entry[0]
        (entry[2] / 'curve.jsonl').write_text(''.join(json.dumps(curve[name][g]) + '\n' for g in sorted(curve.get(name, {}))))

    def collect(name, gen, metrics, seconds):
        """The training of generation gen succeeded: metrics into the curve, timing estimate, state."""
        row = curve[name][gen]
        row['train'] = dict(seconds=seconds, epochs=metrics)
        known['train_s'] = .5 * known['train_s'] + .5 * seconds
        state[name]['last_gen'] = gen
        timing.write_text(json.dumps(known, indent=1))

    def halt(name, status, reason, gen):
        stopped.add(name)
        state[name].update(status=status, reason=reason, last_gen=state[name].get('last_gen', gens_from - 1))
        log(phase, 'ARM %s %s before g%02d: %s' % (status.upper(), name, gen, reason))

    def wait_training(name, gen):
        """The training launched earlier for this arm: False when it failed (the arm is then stopped)."""
        run = training[name]
        if run['ok'] is None:                           # finish_train sets run['ok'] itself, so the check must come first
            if not finish_train(run, phase):
                halt(name, 'stopped', 'training of g%02d failed (exit %s, log %s)' % (run['gen'], run['code'], run['log']), gen)
                return False
            collect(name, run['gen'], run['metrics'], run['seconds'])
        write_curve(next(e for e in arms if e[0] == name))
        return True

    for gen in range(gens_from, gens_to + 1):
        for entry in arms:
            name, spec, arm_dir = entry[0], entry[1], entry[2]
            if name in stopped:
                continue
            if name in training and not wait_training(name, gen):
                continue
            marker = arm_stop_marker(name)
            if marker:
                halt(name, 'stopped', 'watchdog marker: ' + marker, gen)
                continue
            group, count = spec['group'], PER_GEN // spec['group']
            first = first_position + (gen - gens_from) * PER_GEN
            sample_root, model = arm_dir / ('g%02d' % gen) / 'sample', arm_dir / ('g%02d' % gen) / 'model.pt'
            trained = model.is_file() and model.with_suffix('.npz').is_file()
            left = (gens_to - gen + 1) * (known['sample_s'] + known['train_s']) + known['eval300_s'] * (1 + max(0, len(eval_gens) - 1))
            if not guard(left):
                halt(name, 'truncated', 'time guard', gen)
                continue
            if not trained and not (sample_root / 'summary.json').is_file():
                progress(phase=phase, arm=name, gen=gen, step='sample')
                try:
                    summary = rollout('sample', sample_root, MANIFEST, json.loads(MANIFEST.read_text()), first, count, group, WORKERS, child_env(),
                                      weights=checkpoint_of(entry, gen - 1)[1], sample_seed=sample_base + gen, phase=phase, arm=name)
                except SystemExit as exc:
                    halt(name, 'stopped', 'sampling of g%02d failed (%s)' % (gen, exc), gen)
                    continue
                known['sample_s'] = .5 * known['sample_s'] + .5 * summary['seconds']
                timing.write_text(json.dumps(known, indent=1))
                curve.setdefault(name, {})[gen] = dict(gen=gen, first=first, count=count, group=group, games=summary['games'], wins=summary['wins'],
                                                       sample_s=summary['seconds'], train=None)
            elif gen not in curve.get(name, {}) and (sample_root / 'summary.json').is_file():
                old = json.loads((sample_root / 'summary.json').read_text())
                curve.setdefault(name, {})[gen] = dict(gen=gen, first=first, count=count, group=group, games=old['games'], wins=old['wins'],
                                                       sample_s=old['seconds'], train=None)
            write_curve(entry)
            if trained:
                state[name]['last_gen'] = max(state[name]['last_gen'], gen)
                if gen in curve.get(name, {}) and curve[name][gen].get('train') is None and train_log(phase, arm_dir, gen).is_file():
                    collect(name, gen, metrics_of(train_log(phase, arm_dir, gen)), known['train_s'])
                continue
            progress(phase=phase, arm=name, gen=gen, step='train')
            training[name] = launch_train(dog, arm_dir, gen, checkpoint_of(entry, gen - 1)[0], spec, train_seed, gpu, phase)
        if gen in eval_gens:
            for entry in arms:
                name = entry[0]
                if name not in stopped and name in training and training[name]['gen'] == gen and not wait_training(name, gen):
                    continue
                if name in stopped:
                    continue
                for split in (('z_dev', 'z_dev2') if gen == max(eval_gens) else ('z_dev',)):
                    root, weights = entry[2] / ('eval_%s_g%02d' % (split, gen)), entry[2] / ('g%02d' % gen) / 'model.npz'
                    if not weights.is_file():
                        continue
                    if not guard(known['eval300_s'] * 2):
                        state[name].setdefault('eval_skipped', []).append('%s_g%02d' % (split, gen))
                        log(phase, 'EVAL SKIPPED %s %s g%02d: time guard' % (name, split, gen))
                        continue
                    progress(phase=phase, arm=name, gen=gen, step='eval_' + split)
                    try:
                        rollout('eval', root, DEV[split], json.loads(DEV[split].read_text()), 0, 300, 1, WORKERS, child_env(), weights=weights,
                                phase=phase, arm=name)
                    except SystemExit as exc:
                        state[name].setdefault('eval_failed', []).append('%s_g%02d' % (split, gen))
                        log(phase, 'EVAL FAILED %s %s g%02d: %s' % (name, split, gen, exc))
    for entry in arms:                                  # nothing of this phase may keep running
        name = entry[0]
        if name in training and training[name]['ok'] is None:
            if not wait_training(name, gens_to + 1):
                continue
        if name not in stopped and state[name]['last_gen'] >= gens_to:
            state[name]['status'] = 'done'
        write_curve(entry)
    timing.write_text(json.dumps(known, indent=1))
    (STATE / ('%s_state.json' % phase)).write_text(json.dumps(state, indent=1))
    progress(phase=phase, step='finished', arms=state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('smoke')
    a3 = commands.add_parser('a3')
    a3.add_argument('--arms', default=','.join(ARM))
    a3.add_argument('--gens', type=int, default=8)
    a3.add_argument('--gpu', type=int, default=1)
    a3.add_argument('--first', type=int, default=0)
    a3.add_argument('--eval-gens', default='4,8')
    cont = commands.add_parser('continue')
    cont.add_argument('--arm', required=True)
    cont.add_argument('--from', dest='from_gen', type=int, required=True)
    cont.add_argument('--to', dest='to_gen', type=int, required=True)
    cont.add_argument('--gpu', type=int, default=1)
    cont.add_argument('--eval-every', type=int, default=8)
    cont.add_argument('--first', type=int, default=None)
    a = parser.parse_args()
    if (STATE / 'STOP').exists():
        raise SystemExit('STOP exists, nothing is started: %s' % (STATE / 'STOP.reason').read_text())
    if a.command == 'smoke':
        return smoke_run()
    with orch.Watchdog() as dog:
        if a.command == 'a3':
            base, phase = TZ / 'zerg_rl/runs/r0_ppo', 'a3'
            arms = []
            for name in a.arms.split(','):
                arm_dir = base / name
                arm_dir.mkdir(parents=True, exist_ok=True)
                if not (arm_dir / 'arm.json').exists():      # never rewritten: it describes the run that created the arm
                    (arm_dir / 'arm.json').write_text(json.dumps(dict(name=name, init=str(INIT_PT), **ARM[name]), indent=1))
                saved = json.loads((arm_dir / 'arm.json').read_text())
                if any(saved[k] != ARM[name][k] for k in ARM[name]):
                    raise SystemExit('%s was created with another specification: %s' % (name, saved))
                arms.append((name, ARM[name], arm_dir, INIT_PT, INIT_NPZ))
            eval_gens = [int(x) for x in a.eval_gens.split(',')]
            log(phase, 'A3 %s: arms %s, generations %d..%d of %d trajectories each, GPU %d, init %s, manifest positions from %d' % (
                'resume' if any((e[2] / 'g01').exists() for e in arms) else 'start', a.arms, 1, a.gens, PER_GEN, a.gpu, INIT_PT.name, a.first))
            state = run_arm_generations(arms, phase, a.first, 1, a.gens, a.gpu, 800, 17, eval_gens, dog)
            log(phase, 'A3 end: %s' % json.dumps({k: (v['status'], v['last_gen']) for k, v in state.items()}))
            return 0
        name, spec = a.arm, ARM[a.arm]
        arm_dir, phase = TZ / 'zerg_rl/runs/r0_ppo' / name, 'fallback'
        start = arm_dir / ('g%02d' % (a.from_gen - 1)) / 'model.pt'
        if not start.is_file():
            raise SystemExit('no checkpoint to continue from: %s' % start)
        first = PER_GEN * (a.from_gen - 1) if a.first is None else a.first
        eval_gens = [g for g in range(a.from_gen, a.to_gen + 1) if g % a.eval_every == 0 or g == a.to_gen]
        log(phase, 'continue %s from g%02d to g%02d, manifest positions from %d, evaluations at %s' % (name, a.from_gen, a.to_gen, first, eval_gens))
        state = run_arm_generations([(name, spec, arm_dir, start, start.with_suffix('.npz'))], phase, first, a.from_gen, a.to_gen, a.gpu, 800, 17, eval_gens, dog)
        log(phase, 'continue end: %s' % json.dumps({k: (v['status'], v['last_gen']) for k, v in state.items()}))
        return 0


def smoke_run():
    """Two openings x two members under .tmp_l8, one training epoch with every option, two greedy games."""
    root = RS / '.tmp_l8' / 'l8_smoke'
    if root.exists():
        raise SystemExit('smoke root exists: %s' % root)
    root.mkdir(parents=True)
    with orch.Watchdog() as dog:
        sample = rollout('sample', root / 'sample', MANIFEST, json.loads(MANIFEST.read_text()), 0, 2, 2, 2, child_env(), weights=INIT_NPZ, sample_seed=800, phase='smoke')
        log('smoke', 'stochastic sampling of the BC base: %d games, %d wins' % (sample['games'], sample['wins']))
        argv = train_argv(INIT_PT, root / 'sample', root / 'model.pt', dict(kl=0.05, baseline=0.5, hp=0.05), 17)
        argv[argv.index('--epochs') + 1] = '1'
        argv[argv.index('--batch-size') + 1] = '2'
        log_path = TZ / 'logs' / 'l8_smoke' / 'g01_train.log'
        log_path.parent.mkdir(parents=True, exist_ok=True)
        run = dict(child=dog.spawn(argv, log_path, child_env(1)), gen=1, output=root / 'model.pt', log=log_path, started=time.time(), ok=None)
        ok = finish_train(run, 'smoke')
        evaluation = rollout('eval', root / 'eval', DEV['z_dev'], json.loads(DEV['z_dev'].read_text()), 0, 2, 1, 2, child_env(), weights=root / 'model.npz', phase='smoke')
        log('smoke', 'greedy evaluation of the trained checkpoint: %d games, %d wins; training ok: %s' % (evaluation['games'], evaluation['wins'], ok))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
