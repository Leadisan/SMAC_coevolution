"""External scheduler for rl_v3: parallel sampling, one PPO generation, and a watchdog on every process it starts.

Standard library only. It calls rl_v3 command lines and never edits anything under rl_v3/.
Every path argument is taken relative to the study directory; the children run there.

  rlv3_orchestrator.py sample --weights W.npz --output ROOT --manifest M.json --first A --count N --workers W [--mode ...]
                             (or, without a manifest, --opening-seed BASE --episodes E --stride S)
        W independent `rl_v3/rollout.py` processes, one output directory and one disjoint slice of openings each.
        Afterwards every shard is checked: collection complete, one record per opening, seeds unique and inside the
        manifest, the right model, native SC2 process closed. Sampling by opening seed registers the seeds used.
  rlv3_orchestrator.py train --generation K --checkpoint PREV.pt --collections DIR [DIR ...] --output NEW.pt [...]
        One `rl_v3/ppo_train.py` run on all shards of the generation; its per-epoch JSON lines are averaged and
        appended with the sampling win rate (and, with --dev-count, the win rate on the development tracking
        manifest) to the curve file, one JSON line per generation.
  rlv3_orchestrator.py dev --weights W.npz --output ROOT [--count 300 --workers 15 --mode full_team]
        Greedy games of one checkpoint on a manifest in parallel processes; on the development tracking manifest
        every game is paired with frozen G's result for the same opening (rescued / lost).
  rlv3_orchestrator.py check
        Report SC2 processes, study-related Python processes and GPU compute processes; exit status 1 if any remains.

Watchdog. Every child runs in its own process group with PR_SET_PDEATHSIG (it gets SIGTERM if this script dies).
When a child fails, when this script receives SIGINT/SIGTERM/SIGHUP, or when it exits for any other reason, all
children are stopped (SIGTERM, 15 s, then SIGKILL) and every SC2 process this run left behind is terminated the
same way. Such a process is recognised by its process group: every child is a session leader and an SC2 process
started by it inherits that group. SC2 processes that appeared meanwhile in any other group belong to somebody
else's job and are left alone (they are only reported). Processes are identified through /proc (executable, owner
and process group), not by pattern.
"""
import argparse
import atexit
import ctypes
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

STUDY = Path(__file__).resolve().parent.parent
ROOT = STUDY.parents[1]
NATIVE = ROOT / 'SMAC_skills/sc2_skill_adapter/.venv/bin/python'
TRAIN = ROOT / '.venv-coevolution/bin/python'
CURVE = STUDY / 'trials/rlv3_ppo_curve.jsonl'
LEDGER = STUDY / 'trials/rlv3_sampling_ledger.jsonl'
BASELINE = STUDY / 'trials/ppo_dev_eval_baseline.json'
USED = STUDY / 'trials/used_seeds.json'
DEV_MANIFEST = STUDY / 'trials/manifests/ppo_dev_eval.json'
STUDY_SCRIPTS = ('rl_v3/', 'rlv3_eval_manifest.py', 'trials/run.py', 'trials/gdemo.py', 'trials/p0_run.py', 'bc_train_launch.py')


class Interrupted(Exception):
    pass


class ChildFailed(Exception):
    def __init__(self, pid, code):
        super().__init__('child %d exited with status %s' % (pid, code))


# ------------------------------------------------------------------ processes, seen through /proc
def processes():
    out = []
    for name in os.listdir('/proc'):
        if not name.isdigit():
            continue
        try:
            with open('/proc/%s/cmdline' % name, 'rb') as handle:
                command = handle.read().replace(b'\0', b' ').decode('utf-8', 'replace').strip()
            executable = os.readlink('/proc/%s/exe' % name)
            owner = os.stat('/proc/%s' % name).st_uid
        except OSError:
            continue
        if command:
            out.append((int(name), owner, executable, command))
    return out


def sc2_pids(owner=None):
    return sorted(pid for pid, uid, exe, _ in processes() if exe.endswith('/SC2_x64') and (owner is None or uid == owner))


def pgid(pid):
    try:
        return os.getpgid(pid)
    except OSError:                                # the process exited in the meantime
        return None


def study_python():
    mine = {os.getpid(), os.getppid()}
    return sorted(pid for pid, _, exe, command in processes()
                  if pid not in mine and 'python' in Path(exe).name and any(mark in command for mark in STUDY_SCRIPTS))


def gpu_processes():
    """GPU compute processes by owner: 'mine', 'other user', or 'gone' (a pid that no longer exists). None if nvidia-smi fails."""
    try:
        text = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'],
                              capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    owners = {pid: uid for pid, uid, _, _ in processes()}
    out = []
    for line in text.splitlines():
        fields = [x.strip() for x in line.split(',')]
        if len(fields) >= 2 and fields[0].isdigit():
            pid = int(fields[0])
            out.append(dict(pid=pid, memory=fields[1], owner='gone' if pid not in owners else 'mine' if owners[pid] == os.getuid() else 'other user'))
    return out


def terminate(pids, grace):
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.time() + grace
    while time.time() < deadline and any(Path('/proc/%d' % pid).exists() for pid in pids):
        time.sleep(.2)
    for pid in pids:
        if Path('/proc/%d' % pid).exists():
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass


def _pdeathsig():
    try:
        ctypes.CDLL('libc.so.6').prctl(1, signal.SIGTERM, 0, 0, 0)      # PR_SET_PDEATHSIG
    except OSError:
        pass


def child_env(gpu=None):
    env = {key: value for key, value in os.environ.items() if not key.lower().endswith('_proxy')}
    temporary = STUDY / 'tmp'
    temporary.mkdir(exist_ok=True)
    env.update(SC2PATH=str(ROOT / 'StarCraftII'), PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    env.update(TMPDIR=str(temporary), TMP=str(temporary), TEMP=str(temporary))
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    return env


class Watchdog:
    def __init__(self):
        self.children, self.swept, self.foreign = [], [], []
        self.before = set(sc2_pids(os.getuid()))
        self.closed = False

    def __enter__(self):
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, self._on_signal)
        atexit.register(self.cleanup)
        return self

    def __exit__(self, *exc):
        self.cleanup()

    def _on_signal(self, signum, frame):
        raise Interrupted('signal %d' % signum)

    def spawn(self, argv, log, env):
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open('ab') as handle:
            child = subprocess.Popen([str(x) for x in argv], cwd=str(STUDY), env=env, stdin=subprocess.DEVNULL,
                                     stdout=handle, stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=_pdeathsig)
        self.children.append(child)
        return child

    def wait(self):
        """Block until every child has exited with status 0; a child that failed, even before the first check, is an error."""
        while True:
            for child in self.children:
                if child.poll() not in (None, 0):
                    raise ChildFailed(child.pid, child.returncode)
            if not any(child.poll() is None for child in self.children):
                return
            time.sleep(1.)

    def wait_all(self):
        """Block until every child has exited and return (pid, status) of the failures, without stopping the others."""
        while any(child.poll() is None for child in self.children):
            time.sleep(1.)
        return [(child.pid, child.returncode) for child in self.children if child.returncode != 0]

    def cleanup(self):
        if self.closed:
            return
        self.closed = True
        running = [child for child in self.children if child.poll() is None]
        for child in running:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except OSError:
                pass
        deadline = time.time() + 15
        while time.time() < deadline and any(child.poll() is None for child in running):
            time.sleep(.2)
        for child in running:
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except OSError:
                    pass
        time.sleep(1.)
        # A child is a session leader (spawn uses start_new_session) and SC2 does not leave its group, so an SC2
        # process of this run is always in the group of one of the children, even after that child has exited.
        groups = {child.pid for child in self.children}
        appeared = [pid for pid in sc2_pids(os.getuid()) if pid not in self.before]
        self.foreign = [pid for pid in appeared if pgid(pid) not in groups]
        self.swept = [pid for pid in appeared if pgid(pid) in groups]
        if self.swept:
            terminate(self.swept, 5.)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def inside(path):
    """Every path argument is taken relative to the study directory."""
    path = Path(path)
    path = (path if path.is_absolute() else STUDY / path).resolve()
    if not path.is_relative_to(STUDY):
        raise SystemExit('path must stay inside the study directory: %s' % path)
    return path


# ------------------------------------------------------------------ sampling
def plan(a):
    if a.workers < 1:
        raise SystemExit('--workers must be positive')
    if a.manifest:
        a.manifest = inside(a.manifest)
        manifest = json.loads(a.manifest.read_text())
        total = len(manifest['episodes'])
        first = a.first
        count = a.count if a.count is not None else total - first
        if first < 0 or count < 1 or first + count > total:
            raise SystemExit('slice [%d, %d) is outside the manifest of %d episodes' % (first, first + count, total))
        if count % a.workers:
            raise SystemExit('--count must be a multiple of --workers')
    else:
        manifest, first = None, 0
        count = a.workers * a.episodes
        if a.episodes < 1 or a.stride < a.episodes or a.opening_seed is None:
            raise SystemExit('seed mode needs --opening-seed, --episodes and a --stride of at least --episodes')
    size = count // a.workers
    return manifest, [dict(worker=w, first=first + w * size, count=size) for w in range(a.workers)]


def rollout_argv(a, weights, output, job):
    argv = [NATIVE, 'rl_v3/rollout.py', '--output', output / job['name'], '--weights', weights, '--mode', a.mode]
    if a.manifest:
        argv += ['--manifest', a.manifest, '--start', job['first'], '--count', job['count']]
    else:
        argv += ['--opening-seed', job['seed0'], '--episodes', job['count']]
    argv += ['--group-size', a.group_size, '--sample-seed', a.sample_seed]
    if a.require_distinct_groups:
        argv.append('--require-distinct-groups')
    return argv


def runs(positions):
    """Contiguous (first, count) runs of a sorted list of positions."""
    out = []
    for position in positions:
        if out and out[-1][0] + out[-1][1] == position:
            out[-1][1] += 1
        else:
            out.append([position, 1])
    return out


def run_positions(root, jobs, make_argv, finished, env, retries=3):
    """Run the jobs in parallel. A child that exits non-zero (in practice an SC2 start failure) does not stop the
    others: once every child has exited, the positions the failed children left unfinished are relaunched in fresh
    directories, at most `retries` times. A signal, or the death of this script, still stops everything at once.
    Returns every job that was run."""
    history, swept = [], []
    with Watchdog() as dog:
        for attempt in range(retries + 1):
            spawned = len(dog.children)
            for job in jobs:
                dog.spawn(make_argv(job), root / (job['name'] + '.log'), env)
            dog.wait_all()
            failed = [child for child in dog.children[spawned:] if child.returncode != 0]
            history += jobs
            if not failed:
                break
            left = {p for job in jobs for p in range(job['first'], job['first'] + job['count']) if not finished(root / job['name'], p)}
            print('attempt %d: %d of %d processes exited with an error, %d positions unfinished' % (attempt + 1, len(failed), len(jobs), len(left)),
                  file=sys.stderr, flush=True)
            if not left:
                break
            if attempt == retries:
                raise SystemExit('%d positions still unfinished after %d attempts (first: %d)' % (len(left), retries + 1, min(left)))
            jobs = [dict(job, first=first, count=count, name='%sr%d_%d' % (job['name'].split('r')[0], attempt + 1, k),
                         seed0=None if job.get('seed0') is None else job['seed0'] + first - job['first'])
                    for job in jobs for k, (first, count) in enumerate(runs(sorted(p for p in left if job['first'] <= p < job['first'] + job['count'])))]
        swept = dog.swept
    if dog.foreign:
        print('SC2 processes of another job appeared and were left alone: %s' % dog.foreign, file=sys.stderr, flush=True)
    return history, swept


def shard_finished(a):
    return lambda folder, position: all((folder / ('g%04d_m%02d' % (position, member)) / 'result.json').is_file() for member in range(a.group_size))


def verify_sample(a, weights, manifest, jobs, output):
    """Every opening of every job must be present exactly once over all job directories (resumed positions live in
    the retry directory), with the right seed and model and a closed SC2 process; seeds must not repeat."""
    digest = sha256(weights)
    seeds, found, wins = set(), {}, 0
    for job in jobs:
        folder = output / job['name']
        for position in range(job['first'], job['first'] + job['count']):
            expected = manifest['episodes'][position]['sc2_seed'] if manifest else job['seed0'] + position - job['first']
            for member in range(a.group_size):
                shard = folder / ('g%04d_m%02d' % (position, member))
                if not (shard / 'result.json').is_file():
                    continue                         # not finished in this directory: done in a retry, or missing (checked below)
                if (position, member) in found:
                    raise SystemExit('position %d (group member %d) was played twice: %s and %s' % (position, member, found[(position, member)], shard))
                found[(position, member)] = shard
                if not (shard / 'episode.npz').is_file():
                    raise SystemExit('shard %s has no episode data' % shard)
                result = json.loads((shard / 'result.json').read_text())
                meta = result['metadata']
                if meta['sc2_seed'] != expected or not result['native_process_closed'] or meta['model_sha256'] != digest:
                    raise SystemExit('shard %s has the wrong opening, an open SC2 process or another model' % shard)
                if (meta['sc2_seed'], member) in seeds:
                    raise SystemExit('duplicate opening: seed %d, group member %d' % (meta['sc2_seed'], member))
                seeds.add((meta['sc2_seed'], member))
                wins += result['episode']['outcome'] == 'win'
    expected_all = {(p, m) for job in jobs for p in range(job['first'], job['first'] + job['count']) for m in range(a.group_size)}
    if expected_all - set(found):
        raise SystemExit('%d shards are missing (first: position %d)' % (len(expected_all - set(found)), min(expected_all - set(found))[0]))
    games = len(found)
    return dict(command='sample', mode=a.mode, weights=str(weights), model_sha256=digest, output=str(output), workers=a.workers,
                manifest=None if not manifest else str(a.manifest), games=games, wins=wins, win_rate=wins / games,
                distinct_seeds=len({seed for seed, _ in seeds}), complete=True,
                jobs=[dict(name=j['name'], first=j['first'], count=j['count']) for j in jobs])


def cmd_verify(a):
    """Check a sampling root again (after a verification bug or an interrupted report); never plays a game."""
    output, weights = inside(a.output), inside(a.weights)
    jobs = []
    for selection in sorted(output.glob('w*/selection.json')):
        provenance = json.loads(selection.read_text())
        positions = provenance['positions']
        jobs.append(dict(name=selection.parent.name, first=positions[0], count=len(positions)))
    if not jobs:
        raise SystemExit('no worker directory with a selection record under %s' % output)
    a.mode, a.workers, a.group_size = a.mode or 'recorded', len(jobs), 1
    a.manifest = inside(a.manifest) if a.manifest else None
    manifest = json.loads(Path(a.manifest).read_text()) if a.manifest else None
    report = verify_sample(a, weights, manifest, jobs, output)
    report.update(status='complete', reverified=True, jobs=report['jobs'])
    (output / 'orchestration.json').write_text(json.dumps(report, indent=1) + '\n')
    print('verification complete: %d games in %d directories, %d wins (%.1f%%), %d distinct seeds' % (
        report['games'], len(jobs), report['wins'], 100 * report['win_rate'], report['distinct_seeds']))
    return 0


def cmd_sample(a):
    weights, output = inside(a.weights), inside(a.output)
    if not weights.is_file():
        raise SystemExit('weights not found: %s' % weights)
    if output.exists():
        raise SystemExit('output already exists: %s' % output)
    manifest, jobs = plan(a)
    for job in jobs:
        job.update(name='w%02d' % job['worker'], seed0=None if manifest else a.opening_seed + job['worker'] * a.stride)
    for job in jobs:
        print('worker %d: %s' % (job['worker'], ' '.join(str(x) for x in rollout_argv(a, weights, output, job)[2:])))
    if a.dry_run:
        return 0
    used = set(json.loads(USED.read_text())) if USED.exists() else set()
    fresh = {job['seed0'] + i for job in jobs for i in range(job['count'])} if not manifest else set()
    if fresh & used:
        raise SystemExit('opening seeds already used: %d overlapping' % len(fresh & used))
    output.mkdir(parents=True)
    started, failure, history, swept = time.time(), None, [], []
    try:
        history, swept = run_positions(output, jobs, lambda job: rollout_argv(a, weights, output, job), shard_finished(a), child_env())
    except BaseException as exc:                  # unfinished after the retries, a signal, anything
        failure = exc
    if swept:
        print('SC2 processes left behind and terminated: %s' % swept, file=sys.stderr)
    if failure is not None:
        (output / 'orchestration.json').write_text(json.dumps(dict(command='sample', status='failed', error=repr(failure), swept_sc2=swept), indent=1) + '\n')
        raise SystemExit('sampling failed: %r' % failure)
    report = verify_sample(a, weights, manifest, history, output)
    report.update(status='complete', elapsed_s=round(time.time() - started, 1), swept_sc2=swept)
    if not manifest:
        USED.write_text(json.dumps(sorted(used | {job['seed0'] + i for job in history for i in range(job['count'])})))
    with LEDGER.open('a') as handle:
        handle.write(json.dumps(dict(time=datetime.now().isoformat(timespec='seconds'), output=str(output), model_sha256=report['model_sha256'],
                                     manifest=report['manifest'], jobs=report['jobs'], games=report['games'])) + '\n')
    (output / 'orchestration.json').write_text(json.dumps(report, indent=1) + '\n')
    print('sampling complete: %d games in up to %d parallel processes, %d wins (%.1f%%), %d distinct seeds, SC2 swept %s, %.0f s' % (
        report['games'], a.workers, report['wins'], 100 * report['win_rate'], report['distinct_seeds'], report['swept_sc2'], report['elapsed_s']))
    return 0 if not report['swept_sc2'] else 2


# ------------------------------------------------------------------ one training generation
def json_rows(log):
    rows = []
    for line in log.read_text().splitlines():
        if line.startswith('{'):
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


def collected(collections):
    """Games and wins from the finished shards themselves (a resumed directory has no collection.json)."""
    wins = games = 0
    for folder in collections:
        for path in sorted(folder.rglob('result.json')):
            if not path.parent.name.startswith('g'):
                continue
            games += 1
            wins += json.loads(path.read_text())['episode']['outcome'] == 'win'
    return games, wins


def cmd_train(a):
    checkpoint, output = inside(a.checkpoint), inside(a.output)
    collections = [inside(c) for c in a.collections]
    if not checkpoint.is_file():
        raise SystemExit('checkpoint not found: %s' % checkpoint)
    if output.exists() or output.with_suffix('.npz').exists():
        raise SystemExit('output already exists (nothing is overwritten): %s' % output)
    for folder in collections:
        # A process that hit an SC2 start failure leaves no collection.json: the games it finished, if any, are still
        # read by rl_v3's trainers (every episode.npz under the directory), the rest of its positions live in a retry
        # directory, and it may have finished nothing at all. Such a process has started (it wrote its selection);
        # what is never accepted is an episode without its record.
        started = (folder / 'selection.json').is_file() and (folder / 'manifest.json').is_file()
        finished = any(folder.glob('g[0-9][0-9][0-9][0-9]_m[0-9][0-9]/result.json'))
        unrecorded = [p.parent for p in folder.rglob('episode.npz') if not p.with_name('result.json').is_file()]
        if unrecorded:
            raise SystemExit('an episode without its record under %s: %s' % (folder, unrecorded[0]))
        if not (folder / 'collection.json').is_file() and not finished and not started:
            raise SystemExit('not a collection directory: %s' % folder)
    argv = [TRAIN, 'rl_v3/ppo_train.py', '--checkpoint', checkpoint, '--output', output]
    for folder in collections:
        argv += ['--shards', folder]
    argv += ['--epochs', a.epochs, '--batch-size', a.batch_size, '--lr', a.lr, '--entropy-coef', a.entropy_coef, '--kl-coef', a.kl_coef, '--device', a.device]
    if a.ref_checkpoint:
        argv += ['--ref-checkpoint', inside(a.ref_checkpoint)]
    output.parent.mkdir(parents=True, exist_ok=True)
    log = output.parent / (output.stem + '.log')
    print(' '.join(str(x) for x in argv), flush=True)
    if a.dry_run:
        return 0
    started, env = time.time(), child_env(a.gpu)
    with Watchdog() as dog:
        failure = None
        try:
            dog.spawn(argv, log, env)
            dog.wait()
        except BaseException as exc:
            failure = exc
    if dog.swept:
        print('SC2 processes left behind and terminated: %s' % dog.swept, file=sys.stderr)
    if failure is not None:
        raise SystemExit('training failed: %r (log: %s)' % (failure, log))
    rows = [row for row in json_rows(log) if 'value_loss' in row]
    if not rows or not output.is_file():
        raise SystemExit('training produced no metrics or no checkpoint (log: %s)' % log)
    games, wins = collected(collections)
    line = dict(generation=a.generation, time=datetime.now().isoformat(timespec='seconds'), checkpoint=str(output), weights_sha256=sha256(output.with_suffix('.npz')),
                collections=[str(c) for c in collections], episodes=games, sampling=dict(wins=wins, win_rate=wins / games),
                train=dict(epochs=len(rows), per_epoch=rows, **{key: sum(row[key] for row in rows) / len(rows) for key in (
                    'value_loss', 'policy_loss', 'entropy', 'approx_kl', 'reference_kl', 'clip_fraction')}), dev=None)
    if a.dev_count:
        line['dev'] = dev_evaluation(output.with_suffix('.npz'), a.dev_manifest, a.dev_first, a.dev_count, a.dev_workers, a.dev_mode, a.dev_output)
    line['elapsed_s'] = round(time.time() - started, 1)
    line['swept_sc2'] = dog.swept
    with inside(a.curve).open('a') as handle:
        handle.write(json.dumps(line) + '\n')
    print(json.dumps(line), flush=True)
    return 0


def cmd_record(a):
    """Append the curve line of a training run that finished whose report step failed. Plays and trains nothing."""
    output = inside(a.output)
    collections = [inside(c) for c in a.collections]
    log = output.parent / (output.stem + '.log')
    rows = [row for row in json_rows(log) if 'value_loss' in row]
    if not rows or not output.is_file() or not output.with_suffix('.npz').is_file():
        raise SystemExit('no finished training run with metrics at %s' % output)
    games, wins = collected(collections)
    line = dict(generation=a.generation, time=datetime.now().isoformat(timespec='seconds'), checkpoint=str(output),
                weights_sha256=sha256(output.with_suffix('.npz')), collections=[str(c) for c in collections], episodes=games,
                sampling=dict(wins=wins, win_rate=wins / games), dev=None, elapsed_s=None, swept_sc2=[],
                recorded_after='the report step of a finished training run',
                train=dict(epochs=len(rows), per_epoch=rows, **{key: sum(row[key] for row in rows) / len(rows) for key in (
                    'value_loss', 'policy_loss', 'entropy', 'approx_kl', 'reference_kl', 'clip_fraction')}))
    if a.dev_output:
        root = inside(a.dev_output)
        line['dev'] = dev_report(root, [d.name for d in sorted(root.glob('w*')) if d.is_dir()], a.dev_manifest, a.dev_first, a.dev_count,
                                 a.dev_mode, output.with_suffix('.npz'), [], [])
    if any(json.loads(existing).get('generation') == a.generation for existing in inside(a.curve).read_text().splitlines() if existing.strip()):
        raise SystemExit('the curve already has a line for generation %d' % a.generation)
    with inside(a.curve).open('a') as handle:
        handle.write(json.dumps(line) + '\n')
    print('recorded generation %d: episodes %d, sampling wins %d, %s%s' % (
        a.generation, games, wins, {k: round(v, 5) for k, v in line['train'].items() if k != 'per_epoch'},
        '' if not line['dev'] else ', tracking wins %d/%d' % (line['dev']['overall']['wins'], line['dev']['overall']['games'])))


def dev_games(root, names, first, count):
    """Every requested position exactly once. A process that failed before it could write its summary still has the
    games it finished on disk; the rest of its positions live in a retry directory."""
    games = {}
    for name in names:
        folder, path = root / name, root / name / 'summary.json'
        rows = json.loads(path.read_text())['games'] if path.is_file() else [
            dict(position=int(p.parent.name[4:]), outcome=json.loads(p.read_text())['episode']['outcome'])
            for p in sorted(folder.glob('game[0-9][0-9][0-9][0-9]/result.json'))]
        for g in rows:
            if g['position'] in games:
                raise SystemExit('development evaluation played position %d twice' % g['position'])
            games[g['position']] = g
    out = [games[p] for p in sorted(games)]
    if [g['position'] for g in out] != list(range(first, first + count)):
        raise SystemExit('development evaluation did not cover the requested positions')
    return out


def dev_report(root, names, manifest_path, first, count, mode, weights, swept, jobs):
    """Statistics of played development games; paired with frozen G where a baseline exists."""
    manifest_path = inside(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    baseline = json.loads(BASELINE.read_text()) if BASELINE.is_file() and manifest_path == inside(DEV_MANIFEST) else {}
    frozen = {g['index'] - 1: g['outcome'] == 'win' for g in baseline.get('games', [])}
    natural = baseline.get('natural_games', 0)
    games = dev_games(inside(root), names, first, count)

    def block(low, high):
        subset = [g for g in games if low <= g['position'] < high]
        paired = [g for g in subset if g['position'] in frozen]
        rescued = sum(1 for g in paired if not frozen[g['position']] and g['outcome'] == 'win')
        lost = sum(1 for g in paired if frozen[g['position']] and g['outcome'] != 'win')
        return dict(games=len(subset), wins=sum(g['outcome'] == 'win' for g in subset),
                    win_rate=sum(g['outcome'] == 'win' for g in subset) / len(subset) if subset else None,
                    paired_games=len(paired), g_wins=sum(frozen[g['position']] for g in paired), rescued=rescued, lost=lost, net=rescued - lost)
    return dict(manifest=str(manifest_path), mode=mode, weights=str(weights), model_sha256=sha256(weights), first=first, count=count,
                overall=block(first, first + count), natural=block(0, natural) if natural else None,
                hard=block(natural, len(manifest['episodes'])) if natural else None, swept_sc2=swept, jobs=jobs)


def dev_evaluation(weights, manifest_path, first, count, workers, mode, root):
    """Greedy games on a manifest with one checkpoint, in parallel processes; paired with frozen G where a baseline exists."""
    manifest_path = inside(manifest_path)
    json.loads(manifest_path.read_text())
    if count % workers:
        raise SystemExit('--count must be a multiple of the number of workers')
    size = count // workers
    root = inside(root)
    if root.exists():
        raise SystemExit('development evaluation output already exists: %s' % root)
    root.mkdir(parents=True)
    jobs = [dict(worker=w, first=first + w * size, count=size, name='w%02d' % w) for w in range(workers)]
    argv = lambda job: [NATIVE, 'trials/rlv3_eval_manifest.py', '--weights', weights, '--manifest', manifest_path, '--output', root / job['name'],
                        '--first', job['first'], '--count', job['count'], '--mode', mode]
    finished = lambda folder, position: (folder / ('game%04d' % position) / 'result.json').is_file()
    history, swept = run_positions(root, jobs, argv, finished, child_env())
    if swept:
        print('SC2 processes left behind and terminated: %s' % swept, file=sys.stderr)
    return dev_report(root, [job['name'] for job in history], manifest_path, first, count, mode, weights, swept,
                      [dict(name=j['name'], first=j['first'], count=j['count']) for j in history])


def cmd_dev(a):
    weights = inside(a.weights)
    if not weights.is_file():
        raise SystemExit('weights not found: %s' % weights)
    started = time.time()
    report = dev_evaluation(weights, a.manifest, a.first, a.count, a.workers, a.mode, a.output)
    report.update(command='dev', elapsed_s=round(time.time() - started, 1))
    (inside(a.output) / 'summary.json').write_text(json.dumps(report, indent=1) + '\n')
    for name in ('overall', 'natural', 'hard'):
        if report[name] and report[name]['games']:
            b = report[name]
            print('%-7s games %3d  wins %3d  win rate %.2f%%  frozen G wins %s  rescued %s  lost %s  net %s' % (
                name, b['games'], b['wins'], 100 * b['win_rate'], b['g_wins'] if b['paired_games'] else '—',
                b['rescued'] if b['paired_games'] else '—', b['lost'] if b['paired_games'] else '—', b['net'] if b['paired_games'] else '—'))
    print('dev evaluation complete: %d games, %d processes, %.0f s, SC2 swept %s' % (report['count'], a.workers, report['elapsed_s'], report['swept_sc2']))
    return 0 if not report['swept_sc2'] else 2


# ------------------------------------------------------------------ cleanliness
def status():
    return dict(sc2=sc2_pids(), study_python=study_python(), gpu=gpu_processes())


def leftovers(state):
    """What must not be there when nobody is working: SC2, study Python, and GPU processes that are ours or already gone."""
    return dict(sc2=state['sc2'], study_python=state['study_python'],
                gpu=None if state['gpu'] is None else [g['pid'] for g in state['gpu'] if g['owner'] != 'other user'])


def cmd_check(a):
    state, left = status(), leftovers(state)
    print('SC2 processes: %s' % (state['sc2'] or 'none'))
    print('study-related Python processes: %s' % (state['study_python'] or 'none'))
    print('GPU compute processes: %s' % (state['gpu'] if state['gpu'] is not None else 'unknown (nvidia-smi unavailable)'))
    for pid in left['study_python'] + left['sc2']:
        try:
            print('  %d %s' % (pid, Path('/proc/%d/cmdline' % pid).read_bytes().replace(b'\0', b' ').decode('utf-8', 'replace').strip()[:160]))
        except OSError:
            pass
    clean = not left['sc2'] and not left['study_python'] and left['gpu'] == []
    print('clean: %s' % ('yes' if clean else 'NO'))
    return 0 if clean else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    sample = commands.add_parser('sample')
    sample.add_argument('--weights', required=True)
    sample.add_argument('--output', required=True)
    sample.add_argument('--mode', default='full_team')
    sample.add_argument('--manifest')
    sample.add_argument('--first', type=int, default=0)
    sample.add_argument('--count', type=int)
    sample.add_argument('--opening-seed', type=int)
    sample.add_argument('--episodes', type=int)
    sample.add_argument('--stride', type=int, default=1000)
    sample.add_argument('--workers', type=int, required=True)
    sample.add_argument('--group-size', type=int, default=1)
    sample.add_argument('--sample-seed', type=int, default=172)
    sample.add_argument('--require-distinct-groups', action='store_true')
    sample.add_argument('--dry-run', action='store_true')
    train = commands.add_parser('train')
    train.add_argument('--generation', type=int, required=True)
    train.add_argument('--checkpoint', required=True)
    train.add_argument('--collections', nargs='+', required=True)
    train.add_argument('--output', required=True)
    train.add_argument('--ref-checkpoint')
    train.add_argument('--kl-coef', type=float, default=0.)
    train.add_argument('--epochs', type=int, default=2)
    train.add_argument('--batch-size', type=int, default=4)
    train.add_argument('--lr', type=float, default=1e-4)
    train.add_argument('--entropy-coef', type=float, default=.01)
    train.add_argument('--device', default='cpu')
    train.add_argument('--gpu', type=int)
    train.add_argument('--curve', default=str(CURVE))
    train.add_argument('--dev-manifest', default=str(DEV_MANIFEST))
    train.add_argument('--dev-count', type=int, default=0)
    train.add_argument('--dev-first', type=int, default=0)
    train.add_argument('--dev-workers', type=int, default=5)
    train.add_argument('--dev-mode', default='full_team')
    train.add_argument('--dev-output')
    train.add_argument('--dry-run', action='store_true')
    record = commands.add_parser('record')
    record.add_argument('--generation', type=int, required=True)
    record.add_argument('--output', required=True)
    record.add_argument('--collections', nargs='+', required=True)
    record.add_argument('--curve', default=str(CURVE))
    record.add_argument('--dev-output', help='a finished development evaluation of this checkpoint, to be attached to the line')
    record.add_argument('--dev-manifest', default=str(DEV_MANIFEST))
    record.add_argument('--dev-first', type=int, default=0)
    record.add_argument('--dev-count', type=int, default=300)
    record.add_argument('--dev-mode', default='full_team')
    verify = commands.add_parser('verify')
    verify.add_argument('--output', required=True)
    verify.add_argument('--weights', required=True)
    verify.add_argument('--manifest')
    verify.add_argument('--mode')
    dev = commands.add_parser('dev')
    dev.add_argument('--weights', required=True)
    dev.add_argument('--output', required=True)
    dev.add_argument('--manifest', default=str(DEV_MANIFEST))
    dev.add_argument('--first', type=int, default=0)
    dev.add_argument('--count', type=int, default=300)
    dev.add_argument('--workers', type=int, default=15)
    dev.add_argument('--mode', default='full_team')
    commands.add_parser('check')
    a = parser.parse_args()
    if a.command == 'sample':
        return cmd_sample(a)
    if a.command == 'train':
        if not a.dev_output:
            a.dev_output = str(inside(a.output).parent / 'dev_eval')
        return cmd_train(a)
    if a.command == 'dev':
        return cmd_dev(a)
    if a.command == 'verify':
        return cmd_verify(a)
    if a.command == 'record':
        return cmd_record(a)
    return cmd_check(a)


if __name__ == '__main__':
    sys.exit(main())
