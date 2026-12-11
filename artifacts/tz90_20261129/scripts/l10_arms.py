"""Work order #L-10, phase 2: one option-RL arm that trains the callable skill S_bane in the bane_response slot.

  l10_arms.py --arm s_bane_sparse_s101 | s_bane_sparse_s202 | s_bane_prob_s101 | s_bane_prob_s202

Common to every arm (no RND, no MI, no win-filtered BC): start s_bane_init/model_best.pt, schedule P0_LEGACY_ZERG,
library K1, training manifest z_ppo_train_bane.json (generation g plays openings [(g-1)*160, g*160) with --group-size 2,
i.e. 320 baneling trajectories per generation, 12 generations = 3,840 trajectories on 1,920 distinct openings),
PPO: --ratio-mode per_agent --group-baseline 0.5 --kl-coef 0.0 --entropy-coef 0.01 --lr 1e-4 --epochs 2 --batch-size 8.
The "prob" arms add only the problem-level relation reward (--reward-schema unit_relational_v1 with
rl_v4/rewards/bane_problem_example.py:reward, cap 0.25); the sparse arms use the terminal 0/1 outcome alone.
The training seed is also the sampling seed (--sample-seed = --training-seed = the arm's seed).

At g06 and g12 the frozen model plays the 600 development openings greedily (option_eval, K1, P0, same training seed).
Every generation appends a row to <arm>/curve.jsonl: sampling win rate, active windows, controlled unit decisions,
approx_kl, per_unit_clip_fraction, entropy, reward_hook_abs_sum, durations. A generation with approx_kl > 0.08 or
per_unit_clip_fraction > 0.45 is flagged (warnings.json); a non-finite metric or a failed step halts the arm.
Resumable: finished samples, models and evaluations are kept. Sampling and evaluation go through l10_collect.py.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

TZ = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129')
RS = TZ.parents[1]
S = RS / 'artifacts/protoss95_glm_20261125'
L10 = TZ / 'scripts'
STATE = L10 / 'l10_state'
ROOT = S / 'rl_v4/runs/l10_bane_loop'
INIT = ROOT / 's_bane_init/model_best.pt'
P0 = S / 'rl_v4/schedules/p0_legacy_zerg.json'
TRAIN_MANIFEST = TZ / 'manifests/z_ppo_train_bane.json'
DEV_MANIFEST = TZ / 'manifests/z_dev12.json'
LOGS = TZ / 'logs/l10_arms'
SC2PY = RS / 'SMAC_skills/sc2_skill_adapter/.venv/bin/python'
TRAINPY = RS / '.venv-coevolution/bin/python'
T0 = int(os.environ.get('L10_T0', 0))
WRAP_UP_S = 7.25 * 3600
GENS, OPENINGS, GROUP, DEV_GAMES = 12, 160, 2, 600
EVAL_AT = (6, 12)
KL_WARN, CLIP_WARN = 0.08, 0.45
COMMON = ['--ratio-mode', 'per_agent', '--group-baseline', '0.5', '--kl-coef', '0.0', '--entropy-coef', '0.01', '--lr', '1e-4', '--epochs', '2', '--batch-size', '8', '--device', 'cuda:0']
REWARD = ['--reward-schema', 'unit_relational_v1', '--reward-hook', 'rl_v4/rewards/bane_problem_example.py:reward', '--reward-cap', '0.25']
ARMS = dict(s_bane_sparse_s101=dict(seed=101, reward=False), s_bane_sparse_s202=dict(seed=202, reward=False),
            s_bane_prob_s101=dict(seed=101, reward=True), s_bane_prob_s202=dict(seed=202, reward=True))


def elapsed():
    return int(time.time()) - T0


def log(message):
    line = '%s +%d:%02d:%02d %s' % (time.strftime('%T'), elapsed() // 3600, elapsed() // 60 % 60, elapsed() % 60, message)
    print(line, flush=True)
    with (TZ / 'logs/l10_arms_driver.log').open('a') as handle:
        handle.write(line + '\n')


class Arm:
    def __init__(self, name, gens):
        self.name, self.gens, self.seed = name, gens, ARMS[name]['seed']
        self.root = ROOT / name
        self.root.mkdir(parents=True, exist_ok=True)
        self.state_file = self.root / 'arm_state.json'
        self.state = json.loads(self.state_file.read_text()) if self.state_file.is_file() else dict(status='running', last_gen=0, warnings=[], eval_failed=[])
        self.curve_file = self.root / 'curve.jsonl'
        self.curve = {row['gen']: row for row in map(json.loads, self.curve_file.read_text().splitlines())} if self.curve_file.is_file() else {}
        self.state['last_gen'] = max([0] + [g for g, row in self.curve.items() if row.get('train')])
        self.timing = dict(sample_s=17. * 320 / 20, train_s=90., eval_s=320.)
        self.save()

    def save(self):
        self.state_file.write_text(json.dumps(self.state, indent=1) + '\n')
        self.curve_file.write_text(''.join(json.dumps(self.curve[g]) + '\n' for g in sorted(self.curve)))

    def halt(self, status, reason):
        self.state.update(status=status, reason=reason)
        self.save()
        log('ARM %s %s: %s' % (self.name, status.upper(), reason))

    def stopped(self):
        marker = STATE / ('ARM_STOP_%s' % self.name)
        return marker.read_text().strip() if marker.exists() else None

    def allowed(self, seconds):
        """False once the watchdog's time guard is up and the rest of the arm would not fit before the wrap-up."""
        marker = STATE / 'STOP'
        if not marker.exists():
            return True
        reason = (STATE / 'STOP.reason').read_text() if (STATE / 'STOP.reason').exists() else 'STOP'
        return 'time guard' in reason and elapsed() + seconds <= WRAP_UP_S

    def collect(self, mode, argv, out, log_path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        command = [str(SC2PY), str(L10 / 'l10_collect.py'), '--mode', mode] + argv + ['--output', str(out)]
        with log_path.open('a') as handle:
            code = subprocess.call(command, cwd=str(TZ), stdout=handle, stderr=subprocess.STDOUT)
        return code

    def sample(self, gen):
        out = self.root / ('g%02d' % gen) / 'sample'
        if (out / 'summary.json').is_file():
            return json.loads((out / 'summary.json').read_text())
        first = (gen - 1) * OPENINGS
        weights = (self.root / ('g%02d' % (gen - 1)) / 'model.npz') if gen > 1 else INIT.with_suffix('.npz')
        argv = ['--library', 'K1', '--weights', str(weights), '--schedule', str(P0), '--manifest', str(TRAIN_MANIFEST), '--start', str(first), '--count', str(OPENINGS),
                '--group-size', str(GROUP), '--sample-seed', str(self.seed), '--training-seed', str(self.seed)]
        log('sample %s g%02d: openings %d..%d x %d' % (self.name, gen, first, first + OPENINGS - 1, GROUP))
        started = time.time()
        if self.collect('option_train', argv, out, LOGS / self.name / ('g%02d_sample.log' % gen)) != 0 or not (out / 'summary.json').is_file():
            self.halt('stopped', 'sampling of g%02d incomplete' % gen)
            return None
        summary = json.loads((out / 'summary.json').read_text())
        summary['wall_seconds'] = round(time.time() - started, 1)
        log('sample %s g%02d done: %d games, %d wins, %d windows in %d games, %.0f s' % (self.name, gen, summary['games'], summary['wins'], summary['active_windows'], summary['games_with_window'], summary['wall_seconds']))
        if summary['games'] != OPENINGS * GROUP or summary['problems'] or summary['swept_sc2']:
            self.halt('stopped', 'sampling of g%02d is not a clean block' % gen)
            return None
        self.timing['sample_s'] = summary['wall_seconds'] if 'sample_measured' not in self.timing else .5 * self.timing['sample_s'] + .5 * summary['wall_seconds']
        self.timing['sample_measured'] = True
        return summary

    def train(self, gen, sample):
        folder = self.root / ('g%02d' % gen)
        model, report_path, log_path = folder / 'model.pt', folder / 'model.training.json', LOGS / self.name / ('g%02d_train.log' % gen)
        if model.is_file() and model.with_suffix('.npz').is_file():          # a finished generation is never retrained
            rows = self.rows(log_path) if log_path.is_file() else []
        else:
            previous = (self.root / ('g%02d' % (gen - 1)) / 'model.pt') if gen > 1 else INIT
            command = [str(TRAINPY), '-m', 'rl_v4.ppo_train', '--race', 'zerg', '--checkpoint', str(previous), '--shards', str(folder / 'sample'),
                       '--output', str(model), '--seed', str(self.seed)] + COMMON + (REWARD if ARMS[self.name]['reward'] else [])
            log_path.parent.mkdir(parents=True, exist_ok=True)
            if log_path.exists():
                log_path.rename(log_path.with_name('%s.interrupted_%d.log' % (log_path.stem, int(time.time()))))
            log('train %s g%02d %s' % (self.name, gen, 'problem reward' if ARMS[self.name]['reward'] else 'sparse'))
            started = time.time()
            with log_path.open('w') as handle:
                code = subprocess.call(command, cwd=str(S), stdout=handle, stderr=subprocess.STDOUT)
            rows = self.rows(log_path)
            finite = bool(rows) and all(math.isfinite(float(v)) for row in rows for v in row.values() if isinstance(v, (int, float)) and not isinstance(v, bool))
            if code != 0 or not finite or not (model.is_file() and model.with_suffix('.npz').is_file()):
                self.halt('stopped', 'training of g%02d failed (exit %s, %d epoch rows, log %s)' % (gen, code, len(rows), log_path))
                return None, None
            self.timing['train_s'] = round(time.time() - started, 1) if 'train_measured' not in self.timing else .5 * self.timing['train_s'] + .5 * round(time.time() - started, 1)
            self.timing['train_measured'] = True
        return rows, json.loads(report_path.read_text()) if report_path.is_file() else {}

    @staticmethod
    def rows(log_path):
        out = []
        for line in log_path.read_text().splitlines():
            if line.startswith('{') and '"value_loss"' in line:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
        return out

    def evaluate(self, gen):
        out = self.root / ('eval_g%02d' % gen)
        if (out / 'summary.json').is_file():
            return
        argv = ['--library', 'K1', '--weights', str(self.root / ('g%02d' % gen) / 'model.npz'), '--schedule', str(P0), '--manifest', str(DEV_MANIFEST),
                '--start', '0', '--count', str(DEV_GAMES), '--group-size', '1', '--training-seed', str(self.seed)]
        log('eval %s g%02d: %d openings' % (self.name, gen, DEV_GAMES))
        started = time.time()
        code = self.collect('option_eval', argv, out, LOGS / self.name / ('g%02d_eval.log' % gen))
        if code == 0 and (out / 'summary.json').is_file():
            summary = json.loads((out / 'summary.json').read_text())
            log('eval %s g%02d done: %d games, %d wins, %.0f s' % (self.name, gen, summary['games'], summary['wins'], time.time() - started))
            self.timing['eval_s'] = round(time.time() - started) if 'eval_measured' not in self.timing else .5 * self.timing['eval_s'] + .5 * round(time.time() - started)
            self.timing['eval_measured'] = True
        else:
            self.state['eval_failed'].append(gen)
            self.save()
            log('eval %s g%02d FAILED (exit %s)' % (self.name, gen, code))

    def generation(self, gen):
        marker = self.stopped()
        if marker:
            self.halt('stopped', 'watchdog marker: ' + marker)
            return False
        sample = self.sample(gen)
        if sample is None:
            return False
        rows, report = self.train(gen, sample)
        if rows is None:
            return False
        mean = lambda k: (sum(r[k] for r in rows if k in r) / max(1, sum(1 for r in rows if k in r))) if any(k in r for r in rows) else None   # noqa: E731
        warnings = []
        for row in rows:
            if row.get('approx_kl', 0.) > KL_WARN:
                warnings.append('g%02d epoch %d approx_kl %.4f > %.2f' % (gen, row['epoch'], row['approx_kl'], KL_WARN))
            if row.get('per_unit_clip_fraction', 0.) > CLIP_WARN:
                warnings.append('g%02d epoch %d per_unit_clip_fraction %.4f > %.2f' % (gen, row['epoch'], row['per_unit_clip_fraction'], CLIP_WARN))
        self.curve[gen] = dict(
            gen=gen, first=(gen - 1) * OPENINGS, openings=OPENINGS, trajectories=sample['games'], wins=sample['wins'], sample_s=sample.get('wall_seconds'),
            active_windows=sample['active_windows'], games_with_window=sample['games_with_window'],
            train_s=self.timing.get('train_s'), approx_kl=mean('approx_kl'), per_unit_clip_fraction=mean('per_unit_clip_fraction'), entropy=mean('entropy'),
            policy_loss=mean('policy_loss'), value_loss=mean('value_loss'), clip_fraction=mean('clip_fraction'), reward_hook_abs_sum=mean('reward_hook_abs_sum'),
            unshaped_win_rate=mean('unshaped_win_rate'), controlled_unit_decisions=sum(r.get('controlled_unit_decisions', 0) for r in rows),
            report_active_windows=report.get('active_windows'), report_active_episodes=report.get('active_episodes'), report_controlled_unit_decisions=report.get('controlled_unit_decisions'),
            replay=report.get('replay'), reward_hook=(report.get('reward_hook') or {}).get('sha256'), epochs=len(rows), warnings=warnings)
        if warnings:
            self.state['warnings'] += warnings
        self.state['last_gen'] = gen
        self.save()
        log('train %s g%02d done: %d epoch rows, approx_kl %s, per_unit_clip %s, entropy %s, controlled decisions %d%s' % (
            self.name, gen, len(rows), '—' if mean('approx_kl') is None else '%.4f' % mean('approx_kl'), '—' if mean('per_unit_clip_fraction') is None else '%.4f' % mean('per_unit_clip_fraction'),
            '—' if mean('entropy') is None else '%.3f' % mean('entropy'), self.curve[gen]['controlled_unit_decisions'], (' | WARN ' + '; '.join(warnings)) if warnings else ''))
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--arm', required=True, choices=sorted(ARMS))
    parser.add_argument('--gens', type=int, default=GENS)
    a = parser.parse_args()
    if (STATE / 'STOP').exists() and 'time guard' not in (STATE / 'STOP.reason').read_text():
        raise SystemExit('STOP exists, nothing is started: %s' % (STATE / 'STOP.reason').read_text())
    arm = Arm(a.arm, a.gens)
    (arm.root / 'arm.json').write_text(json.dumps(dict(name=a.arm, seed=arm.seed, reward=REWARD if ARMS[a.arm]['reward'] else None, common=COMMON, generations=a.gens,
                                                     openings_per_generation=OPENINGS, group_size=GROUP, init=str(INIT), schedule=str(P0), training_manifest=str(TRAIN_MANIFEST),
                                                     development_manifest=str(DEV_MANIFEST), evaluate_at=list(EVAL_AT), kl_warn=KL_WARN, clip_warn=CLIP_WARN), indent=1) + '\n')
    log('arm %s %s: seed %d, %s' % (a.arm, 'resume' if arm.curve else 'start', arm.seed, 'problem reward' if ARMS[a.arm]['reward'] else 'sparse terminal reward'))
    for gen in range(arm.state['last_gen'] + 1, a.gens + 1):
        left = (a.gens - gen + 1) * (arm.timing['sample_s'] + arm.timing['train_s']) + sum(arm.timing['eval_s'] for g in EVAL_AT if g >= gen)
        if not arm.allowed(left):
            arm.halt('truncated', 'time guard: about %d more minutes needed' % (left // 60))
            break
        if not arm.generation(gen):
            break
        if gen in EVAL_AT:
            arm.evaluate(gen)
    for gen in (g for g in EVAL_AT if g <= arm.state['last_gen'] and g not in arm.state['eval_failed']):
        arm.evaluate(gen)
    if arm.state['status'] == 'running':
        missing = [g for g in EVAL_AT if g <= arm.state['last_gen'] and not (arm.root / ('eval_g%02d' % g) / 'summary.json').is_file()]
        arm.state['status'] = 'stopped' if missing else 'done'
        if missing:
            arm.state['reason'] = 'evaluations missing: %s' % missing
        arm.save()
    log('arm %s end: %s (last gen %d, warnings %d, evals failed %s)' % (a.arm, arm.state['status'], arm.state['last_gen'], len(arm.state['warnings']), arm.state['eval_failed']))
    return 0 if arm.state['status'] == 'done' else 1


if __name__ == '__main__':
    sys.exit(main())
