"""Stage F driver: twelve more KL-PPO generations from the Stage E checkpoint g10, under the weaker anchor g10.

  rlv3_stage_f.py ppo [--start-generation 11] [--generations 12] [--start-hard 5000] [--start-nat 3000] [--first-seed 2011]
        Per generation 400 games on ppo_train_hard and 200 on ppo_train_nat with 20 processes, then one KL-PPO update
        whose reference policy is the anchor. Generation 11 + k plays hard positions start_hard + 400k and natural
        positions start_nat + 200k with sample seed first_seed + k; none of them may have been played before.
        Generations 12, 14, ..., 22 add the 300-game development tracking. Hard circuit breakers, the run stops and
        reports:
          * a failed sampling or training run, a non-finite training metric, approx_kl > 0.05, entropy < 0.015;
          * two consecutive tracking evaluations below 255/300;
          * less than 25 GB free on the data volume (checked every 30 s while a command runs).
        The run also stops when code it depends on changes while it is going (checked before and after every sampling
        and after every training: the rl_v3 modules the pipeline imports, the bridge and the skill library); the
        generations would no longer be one experiment. The two modules of the G-6 hybrid search, which this run
        never calls, are only reported.

  rlv3_stage_f.py sh1 --weights W.npz --output ROOT
        Greedy games of one checkpoint on sh1 positions 0..599 with 15 processes, the protocol of the Stage E wrap-up.

The driver only calls `trials/rlv3_orchestrator.py` (which owns the watchdog) and `trials/rlv3_clean_check.sh`.
The clean check lists every SC2, study and GPU process of this user, and another agent works on this machine at the
same time: a process whose parent is still alive belongs to a job that is running and is left alone; only processes
without a live parent can be leftovers of this run and stop it. Every step is appended to
trials/rlv3_stage_f_progress.log.
"""
import argparse
import ctypes
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

STUDY = Path(__file__).resolve().parent.parent
ROOT = STUDY.parents[1]
ORCH = STUDY / 'trials/rlv3_orchestrator.py'
CLEAN = STUDY / 'trials/rlv3_clean_check.sh'
CURVE = STUDY / 'trials/rlv3_ppo_curve_s3_f.jsonl'
PROGRESS = STUDY / 'trials/rlv3_stage_f_progress.log'
RL_V3, RUNS = STUDY / 'rl_v3', 'rl_v3/runs/ppo_s3_f'
HARD, NAT, SH1 = 'trials/manifests/ppo_train_hard.json', 'trials/manifests/ppo_train_nat.json', 'trials/manifests/sh1.json'
ANCHOR = 'rl_v3/runs/ppo_s3/g10'
FIRST, HARD_GAMES, NAT_GAMES = 11, 400, 200
WATCHED = ('rollout', 'ppo_train', 'evaluate')
# Modules of the G-6 hybrid search: imported by rollout.py but only called in its hybrid mode. An edit there is reported,
# not a breaker, so that work on the hybrid mode does not stop this run; anything else that changes does stop it.
DORMANT = tuple(str((RL_V3 / (name + '.py')).relative_to(ROOT)) for name in ('fm_runtime', 'hybrid_policy'))
SHARED = (ROOT / 'SMAC_skills/sc2_skill_adapter/bridge', ROOT / 'SMAC_skills/skills')
METRICS = ('value_loss', 'policy_loss', 'entropy', 'approx_kl', 'reference_kl', 'clip_fraction')
IMPORT = re.compile(r'^\s*(?:from\s+([\w.]*)\s+import\s+(.+)|import\s+([\w.]+))', re.M)
PATTERNS = ('rl_v3/rollout.py', 'rl_v3/ppo_train.py', 'rl_v3/bc_train.py', 'rl_v3/evaluate.py', 'trials/rlv3_eval_manifest.py',
            'trials/rlv3_orchestrator.py', 'trials/gdemo.py', 'trials/p0_run.py', 'trials/run.py')
RUNNING, STOP = [], []          # the command running now; why this driver has to stop


def log(message):
    line = time.strftime('%Y-%m-%d %H:%M:%S ') + message
    print(line, flush=True)
    with PROGRESS.open('a') as handle:
        handle.write(line + '\n')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def free_gb():
    return shutil.disk_usage(str(STUDY)).free / 2 ** 30


def _pdeathsig():
    try:
        ctypes.CDLL('libc.so.6').prctl(1, signal.SIGINT, 0, 0, 0)     # PR_SET_PDEATHSIG: the orchestrator cleans up if this driver dies
    except OSError:
        pass


def _on_signal(signum, frame):
    STOP.append('signal %d' % signum)
    for proc in RUNNING:
        proc.send_signal(signal.SIGINT)       # the orchestrator's watchdog stops its children and its own SC2 processes


def run(argv):
    """Run one orchestrator command line; returns its exit status."""
    log('$ ' + ' '.join(str(a) for a in argv[1:]))
    proc = subprocess.Popen([str(a) for a in argv], cwd=str(STUDY), preexec_fn=_pdeathsig)
    RUNNING.append(proc)
    low = False
    while proc.poll() is None:
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            low = free_gb() < MIN_FREE
            if low:
                STOP.append('only %.1f GB free on the data volume (limit %d GB)' % (free_gb(), MIN_FREE))
                proc.send_signal(signal.SIGINT)
    RUNNING.remove(proc)
    if low:
        log('free space %.1f GB after the stop' % free_gb())
    return proc.returncode


def orch(*args):
    return run([sys.executable, ORCH, *args])


# ------------------------------------------------------------------ what must not change, and what must not be reused
def core_modules():
    """rl_v3 modules reachable by import from the entry points this pipeline runs."""
    names, pending = set(), list(WATCHED)
    while pending:
        name = pending.pop()
        if name in names or not (RL_V3 / (name + '.py')).is_file():
            continue
        names.add(name)
        for dotted, items, plain in IMPORT.findall((RL_V3 / (name + '.py')).read_text()):
            parts = [part for part in (dotted or plain).split('.') if part]
            pending += parts[-1:]
            pending += [item.strip().split(' as ')[0].strip().strip('()') for item in items.split(',')]
    return sorted(names)


def code_hashes():
    files = [RL_V3 / (name + '.py') for name in core_modules()]
    for folder in SHARED:
        files += sorted(folder.rglob('*.py'))
    return {str(path.relative_to(ROOT)): sha256(path) for path in files}


def code_check(before):
    """(blocking, reported): files changed, added or removed since the start, split by whether they can affect this run."""
    now = code_hashes()
    changed = sorted(name for name in before if name in now and before[name] != now[name])
    gone = sorted(name for name in before if name not in now)
    added = sorted(name for name in now if name not in before)
    touched = changed + gone + added
    return [name for name in touched if name not in DORMANT], [name for name in touched if name in DORMANT]


def code_same(watched, when):
    """False (and a breaker line in the log) when code this run depends on changed since the start."""
    blocking, reported = code_check(watched)
    if reported:
        log('note %s: hybrid-search modules changed, they are not used by this run: %s' % (when, reported))
    if blocking:
        log('CIRCUIT BREAKER %s: code this run depends on changed while it was going: %s' % (when, blocking))
        return not blocking
    return True


def used_positions(manifest):
    """Positions of a training manifest that an earlier sampling under rl_v3/runs has already played."""
    used = set()
    for path in (STUDY / 'rl_v3/runs').rglob('orchestration.json'):
        try:
            report = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if str(report.get('manifest', '')).endswith(Path(manifest).name):
            for job in report.get('jobs', []):
                used.update(range(job['first'], job['first'] + job['count']))
    return used


# ------------------------------------------------------------------ cleanliness
def proc_info(pid):
    try:
        stat = Path('/proc/%d/stat' % pid).read_text()
        parent, start = int(stat[stat.rindex(')') + 2:].split()[1]), int(stat[stat.rindex(')') + 2:].split()[19])
        command = Path('/proc/%d/cmdline' % pid).read_bytes().replace(b'\0', b' ').decode('utf-8', 'replace').strip()
        owner = os.stat('/proc/%d' % pid).st_uid
        executable = os.readlink('/proc/%d/exe' % pid)
    except (OSError, ValueError):
        return None
    return dict(pid=pid, ppid=parent, start=start, command=command, owner=owner, exe=executable)


def without_live_parent(info, table):
    """Reparented to init, or to a process younger than itself: the process that started it is gone."""
    if info['ppid'] == 1:
        return True
    parent = table.get(info['ppid'])
    return parent is None or parent['start'] > info['start']


def own_leftovers():
    """Processes of this user without a live parent that look like SC2, a study runner, or a GPU job of this study."""
    table = {}
    for name in os.listdir('/proc'):
        if name.isdigit():
            info = proc_info(int(name))
            if info:
                table[info['pid']] = info
    sc2 = sorted(i['pid'] for i in table.values() if i['owner'] == os.getuid() and i['exe'].endswith('/SC2_x64')
                 and without_live_parent(i, table))
    study = sorted(i['pid'] for i in table.values() if i['owner'] == os.getuid() and 'python' in Path(i['exe']).name
                   and i['pid'] != os.getpid() and any(p in i['command'] for p in PATTERNS) and without_live_parent(i, table))
    try:
        text = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'],
                              capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        text = ''
    gpu = []
    for line in text.splitlines():
        fields = [x.strip() for x in line.split(',')]
        if fields[0].isdigit():
            info = table.get(int(fields[0]))
            if info is None or (info['owner'] == os.getuid() and without_live_parent(info, table)):
                gpu.append(int(fields[0]))
    return sc2, study, gpu


def clean():
    """The clean-check script must be run before every sampling; only this run's own leftovers stop the run."""
    out = subprocess.run(['bash', str(CLEAN)], capture_output=True, text=True).stdout
    if 'clean: yes' in out:
        log('clean check: yes')
        return True
    sc2, study, gpu = own_leftovers()
    for line in out.splitlines():
        log('  | ' + line)
    if sc2 or study or gpu:
        log('clean check: NO, own leftovers: SC2 %s, study Python %s, GPU %s' % (sc2, study, gpu))
        return False
    log('clean check: NO, but every listed process has a live parent (another job on this machine); none is ours, left alone')
    return True


# ------------------------------------------------------------------ generations
def worker_dirs(root):
    return [str(p.relative_to(STUDY)) for p in sorted(p for p in (STUDY / root).glob('w*') if p.is_dir())]


def sample(weights, root, manifest, first, count, seed, mode, workers, dry=False):
    """True when complete and verified: status 0, or 2 = complete but a stray SC2 process had to be terminated."""
    extra = ['--dry-run'] if dry else []
    return orch('sample', '--weights', weights, '--output', root, '--manifest', manifest, '--first', first, '--count', count,
                '--workers', workers, '--group-size', '1', '--sample-seed', seed, '--mode', mode, *extra) in (0, 2)


def sampled(root):
    """Both sampling parts of a generation finished and were verified."""
    done = True
    for part in ('hard', 'nat'):
        path = STUDY / root / part / 'orchestration.json'
        done = done and path.is_file() and json.loads(path.read_text()).get('status') == 'complete'
    return done


def inside_manifests(hard, nat):
    sizes = {manifest: len(json.loads((STUDY / manifest).read_text())['episodes']) for manifest in (HARD, NAT)}
    return hard + HARD_GAMES <= sizes[HARD] and nat + NAT_GAMES <= sizes[NAT]


def positions(a, g):
    """Positions and seed of generation g: counted from generation 11, so that a run resumed at any generation lands on its own slice."""
    k = g - FIRST
    return a.start_hard + HARD_GAMES * k, a.start_nat + NAT_GAMES * k, a.first_seed + k


def ppo(a):
    watched = code_hashes()
    log('watched code: %d rl_v3 modules (%s), %d files in the bridge and skill library' % (
        len(core_modules()), ', '.join(core_modules()), len(watched) - len(core_modules())))
    # The first generation of this run is sampled by --start-pt (the anchor itself when the run starts at
    # generation 11); every later one by the checkpoint trained in the generation before.
    previous_pt, previous_npz, low, done = a.start_pt or a.anchor_pt, a.npz or a.anchor_npz, 0, 0
    for g in range(a.start_generation, a.start_generation + a.generations):
        if STOP:
            break
        if not code_same(watched, 'before generation %d' % g):
            break
        root = '%s/g%02d' % (RUNS, g)
        hard, nat, seed = positions(a, g)
        if a.reuse_sampling and sampled(root):
            log('generation %d: sampling already complete and verified, reused (hard %d.., natural %d.., seed %d)' % (g, hard, nat, seed))
        else:
            clash = sorted(set(range(hard, hard + HARD_GAMES)) & used_positions(HARD)) + sorted(set(range(nat, nat + NAT_GAMES)) & used_positions(NAT))
            if clash:
                log('CIRCUIT BREAKER before generation %d: positions already played by an earlier run: %s' % (g, clash[:20]))
                break
            if not inside_manifests(hard, nat):
                log('CIRCUIT BREAKER before generation %d: its slice leaves the training manifests (hard %d.., natural %d..)' % (g, hard, nat))
                break
            if not clean() or STOP:
                break
            log('generation %d: hard %d..%d, natural %d..%d, seed %d' % (g, hard, hard + HARD_GAMES - 1, nat, nat + NAT_GAMES - 1, seed))
            if a.dry_run:
                sample(previous_npz, root + '/hard', HARD, hard, HARD_GAMES, seed, a.mode, a.workers, dry=True)
                sample(previous_npz, root + '/nat', NAT, nat, NAT_GAMES, seed, a.mode, a.workers, dry=True)
                return 0
            ok = sample(previous_npz, root + '/hard', HARD, hard, HARD_GAMES, seed, a.mode, a.workers)
            ok = sample(previous_npz, root + '/nat', NAT, nat, NAT_GAMES, seed, a.mode, a.workers) and ok
            if not clean() or STOP:
                break
            if not ok:
                log('CIRCUIT BREAKER: sampling failed in generation %d' % g)
                break
            if not code_same(watched, 'after the sampling of generation %d' % g) or STOP:
                break
        shards = worker_dirs(root + '/hard') + worker_dirs(root + '/nat')
        tracking = (['--dev-count', '300', '--dev-workers', a.track_workers, '--dev-mode', a.mode, '--dev-output', root + '/dev_eval']
                    if g % 2 == 0 else ['--dev-count', '0'])
        code = orch('train', '--generation', g, '--checkpoint', previous_pt, '--collections', *shards, '--output', root + '/model.pt',
                    '--ref-checkpoint', a.anchor_pt, '--kl-coef', a.kl_coef, '--lr', a.lr, '--epochs', a.epochs, '--batch-size', a.batch_size,
                    '--entropy-coef', a.entropy_coef, '--device', 'cuda', '--gpu', a.gpu, '--curve', CURVE, *tracking)
        if STOP:
            break
        if code != 0:
            log('CIRCUIT BREAKER: training failed in generation %d (status %d)' % (g, code))
            break
        if not code_same(watched, 'after the training of generation %d' % g):
            break
        line = json.loads(CURVE.read_text().splitlines()[-1])
        if line.get('generation') != g:
            log('CIRCUIT BREAKER: the curve file has no line for generation %d' % g)
            break
        train, dev = line['train'], line['dev']
        reasons = []
        if line['episodes'] != HARD_GAMES + NAT_GAMES:
            reasons.append('trained on %d episodes, expected %d' % (line['episodes'], HARD_GAMES + NAT_GAMES))
        if not all(math.isfinite(float(train[k])) for k in METRICS):
            reasons.append('a non-finite training metric')
        if train['approx_kl'] > 0.05:
            reasons.append('approx_kl %.4f > 0.05' % train['approx_kl'])
        if train['entropy'] < 0.015:
            reasons.append('entropy %.4f < 0.015' % train['entropy'])
        tracked = ''
        if dev:
            low = low + 1 if dev['overall']['wins'] < a.track_min else 0
            tracked = ' | tracking wins %d/300 (natural %d/%d, hard %d/%d)' % (
                dev['overall']['wins'], dev['natural']['wins'], dev['natural']['games'], dev['hard']['wins'], dev['hard']['games'])
            if low >= 2:
                reasons.append('two consecutive tracking evaluations below %d/300' % a.track_min)
        log('generation %d: sampling %d/%d (%.1f%%) | value_loss %.4f entropy %.4f approx_kl %.4f reference_kl %.4f clip %.4f%s | %.1f GB free' % (
            g, line['sampling']['wins'], line['episodes'], 100 * line['sampling']['win_rate'], train['value_loss'], train['entropy'],
            train['approx_kl'], train['reference_kl'], train['clip_fraction'], tracked, free_gb()))
        if reasons:
            log('CIRCUIT BREAKER at generation %d: %s' % (g, '; '.join(reasons)))
            break
        previous_pt, previous_npz, done = root + '/model.pt', root + '/model.npz', done + 1
    if STOP:
        log('STOPPED: %s' % '; '.join(STOP))
    log('finished after %d trained generation(s) of %d; last checkpoint %s' % (done, a.generations, previous_pt))
    clean()
    return 0


def sh1(a):
    if not clean():
        return 1
    ok = orch('dev', '--weights', a.weights, '--output', a.output, '--manifest', SH1, '--first', '0', '--count', '600',
              '--workers', a.workers, '--mode', a.mode) in (0, 2)
    clean()
    log('sh1 evaluation of %s %s' % (a.weights, 'complete' if ok else 'FAILED'))
    return 0 if ok else 1


def main():
    global MIN_FREE
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('ppo')
    p.add_argument('--mode', default='combat_after_muster')
    p.add_argument('--anchor-pt', default=ANCHOR + '/model.pt')
    p.add_argument('--anchor-npz', default=ANCHOR + '/model.npz')
    p.add_argument('--kl-coef', type=float, default=0.005)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--entropy-coef', type=float, default=0.002)
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--start-generation', type=int, default=FIRST)
    p.add_argument('--generations', type=int, default=12)
    p.add_argument('--start-hard', type=int, default=5000, help='first hard position of generation 11')
    p.add_argument('--start-nat', type=int, default=3000, help='first natural position of generation 11')
    p.add_argument('--first-seed', type=int, default=2011, help='sample seed of generation 11')
    p.add_argument('--workers', type=int, default=20)
    p.add_argument('--track-workers', type=int, default=15)
    p.add_argument('--track-min', type=int, default=255)
    p.add_argument('--min-free-gb', type=float, default=25.)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--npz', help='resume: the .npz that sampled --start-generation (default: the anchor\'s)')
    p.add_argument('--start-pt', help='resume: the .pt whose exported --npz sampled the first generation of this run (default: the anchor)')
    p.add_argument('--reuse-sampling', action='store_true', help='do not sample again a generation whose two parts are complete and verified')
    p.add_argument('--dry-run', action='store_true', help='print the sampling commands of the first generation and stop')
    s = commands.add_parser('sh1')
    s.add_argument('--weights', required=True)
    s.add_argument('--output', required=True)
    s.add_argument('--mode', default='combat_after_muster')
    s.add_argument('--workers', type=int, default=15)
    a = parser.parse_args()
    MIN_FREE = getattr(a, 'min_free_gb', 25.)          # only the ppo command takes --min-free-gb
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _on_signal)
    if a.command == 'ppo':
        last = a.start_generation + a.generations - 1 - FIRST       # offset of the last generation from generation 11
        for manifest, start, games in ((HARD, a.start_hard, HARD_GAMES), (NAT, a.start_nat, NAT_GAMES)):
            size = len(json.loads((STUDY / manifest).read_text())['episodes'])
            if start + games * last + games > size:
                raise SystemExit('positions %d..%d leave %s (%d episodes)' % (start, start + games * last, manifest, size))
    log('=== %s starts: %s' % (a.command, vars(a)))
    return ppo(a) if a.command == 'ppo' else sh1(a)


if __name__ == '__main__':
    sys.exit(main())
