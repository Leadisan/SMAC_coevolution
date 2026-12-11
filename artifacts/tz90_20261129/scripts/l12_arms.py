"""Work order #L-12: one arm = 12 generations of combat_after_muster PPO from the fixed zerg_cam_bc start.
  l12_arms.py --arm m_obs_sparse_s101 | m_ctde_sparse_s101 | m_obs_native_s101 | m_ctde_native_s101 | ..._s202 | ..._s303
Per generation: 200 openings x group 2 of z_ppo_train_12k (block [(g-1)*200, g*200)), --sample-seed seed*100+g (identical for
every arm of a seed), --require-ctde-state; PPO --ratio-mode per_agent --group-baseline 0.5 --kl-coef 0 --entropy-coef 0.01
--lr 1e-4 --epochs 2 --batch-size 8; ctde arms add the CTDE critic flags, native arms add the annealed native reward with
--generation g-1. Greedy evaluation (rl_v4.evaluate --mode combat_after_muster, no ctde requirement, no reward) on z_dev12
(600) at g04, g08 and g12. curve.jsonl keeps per-generation means of every numeric training row. A non-finite metric or an
illegal action halts the arm; approx_kl > 0.08 or ctde_explained_variance < -0.5 is recorded as a warning. Resumable."""
import argparse, json, math, os, subprocess, sys, time
from pathlib import Path

TZ = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129'); RS = TZ.parents[1]; S = RS / 'artifacts/protoss95_glm_20261125'
L12 = TZ / 'scripts'; STATE = L12 / 'l12_state'; ROOT = S / 'rl_v4/runs/l12_g11_stageA'; INIT = ROOT / 'zerg_cam_bc/model_best.pt'
TRAIN_MANIFEST = TZ / 'manifests/z_ppo_train_12k.json'; DEV_MANIFEST = TZ / 'manifests/z_dev12.json'; LOGS = TZ / 'logs/l12_arms'
SC2PY = RS / 'SMAC_skills/sc2_skill_adapter/.venv/bin/python'; LEARNER = RS.parent / 'miniconda3/envs/competition/bin/python'
T0 = int(os.environ.get('L12_T0', 0)); WRAP_UP_S = 6.95 * 3600
GENS, OPENINGS, GROUP, DEV_GAMES, EVAL_AT = 12, 200, 2, 600, (4, 8, 12)
CTDE = ['--ctde-warmup-epochs', '3', '--ctde-lr', '3e-4', '--ctde-hidden', '128', '--value-clip', '0.2']
COMMON = ['--race', 'zerg', '--ratio-mode', 'per_agent', '--group-baseline', '0.5', '--kl-coef', '0.0', '--entropy-coef', '0.01', '--lr', '1e-4', '--epochs', '2', '--batch-size', '8', '--device', 'cuda:0']


def config(name):
    cfg, seed = name[2:].rsplit('_s', 1)
    critic, native = cfg.split('_', 1)
    return dict(seed=int(seed), ctde=critic == 'ctde', native=native == 'native')


def log(message):
    line = '%s +%d:%02d:%02d %s' % (time.strftime('%T'), elapsed() // 3600, elapsed() // 60 % 60, elapsed() % 60, message)
    print(line, flush=True)
    with (TZ / 'logs/l12_arms_driver.log').open('a') as handle:
        handle.write(line + '\n')


def elapsed():
    return int(time.time()) - T0


def allowed(seconds):
    marker = STATE / 'STOP'
    if not marker.exists():
        return True
    reason = (STATE / 'STOP.reason').read_text() if (STATE / 'STOP.reason').exists() else 'STOP'
    return 'time guard' in reason and elapsed() + seconds <= WRAP_UP_S


class Arm:
    def __init__(self, name, gens):
        self.name, self.gens, self.cfg = name, gens, config(name)
        self.root = ROOT / name; self.root.mkdir(parents=True, exist_ok=True)
        self.state_file = self.root / 'arm_state.json'
        self.state = json.loads(self.state_file.read_text()) if self.state_file.is_file() else dict(status='running', warnings=[], eval_failed=[])
        self.curve_file = self.root / 'curve.jsonl'
        self.curve = {row['gen']: row for row in map(json.loads, self.curve_file.read_text().splitlines())} if self.curve_file.is_file() else {}
        self.state['last_gen'] = max([0] + [g for g, row in self.curve.items() if row.get('train')])
        self.timing = dict(sample_s=180., train_s=40., eval_s=250.)
        self.save()

    def save(self):
        self.state_file.write_text(json.dumps(self.state, indent=1) + '\n')
        self.curve_file.write_text(''.join(json.dumps(self.curve[g]) + '\n' for g in sorted(self.curve)))

    def halt(self, status, reason):
        self.state.update(status=status, reason=reason); self.save()
        log('ARM %s %s: %s' % (self.name, status.upper(), reason))

    def collect(self, tool, argv, out, log_path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open('a') as handle:
            return subprocess.call([str(SC2PY), str(L12 / 'l12_collect.py'), '--tool', tool] + argv + ['--output', str(out)], cwd=str(TZ), stdout=handle, stderr=subprocess.STDOUT)

    def sample(self, gen):
        out = self.root / ('g%02d' % gen) / 'sample'
        if not (out / 'summary.json').is_file():
            weights = (self.root / ('g%02d' % (gen - 1)) / 'model.npz') if gen > 1 else INIT.with_suffix('.npz')
            log('sample %s g%02d' % (self.name, gen)); started = time.time()
            code = self.collect('rollout', ['--mode', 'combat_after_muster', '--manifest', str(TRAIN_MANIFEST), '--start', str((gen - 1) * OPENINGS), '--count', str(OPENINGS),
                                            '--group-size', str(GROUP), '--sample-seed', str(self.cfg['seed'] * 100 + gen), '--purpose', 'training', '--require-ctde-state', '--weights', str(weights)],
                                out, LOGS / self.name / ('g%02d_sample.log' % gen))
            if code != 0 or not (out / 'summary.json').is_file():
                return self.halt('stopped', 'sampling of g%02d incomplete' % gen)
            s = json.loads((out / 'summary.json').read_text()); self.timing['sample_s'] = s['seconds']
        return json.loads((out / 'summary.json').read_text())

    @staticmethod
    def rows(path):
        out = []
        for line in path.read_text().splitlines():
            if line.startswith('{') and '"value_loss"' in line:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
        return out

    def train(self, gen, sample):
        folder = self.root / ('g%02d' % gen); model = folder / 'model.pt'; log_path = LOGS / self.name / ('g%02d_train.log' % gen)
        if model.is_file() and model.with_suffix('.npz').is_file():
            rows = self.rows(log_path) if log_path.is_file() else []
        else:
            previous = (self.root / ('g%02d' % (gen - 1)) / 'model.pt') if gen > 1 else INIT
            native = ['--native-reward-coef', '0.5', '--native-reward-end-coef', '0.0', '--native-anneal-generations', '12', '--generation', str(gen - 1), '--native-step-only']
            command = [str(LEARNER), '-m', 'rl_v4.ppo_train', '--checkpoint', str(previous), '--shards', str(folder / 'sample'), '--output', str(model), '--seed', str(self.cfg['seed'])] + COMMON \
                + ['--critic-mode', 'ctde_state' if self.cfg['ctde'] else 'obs'] + (CTDE if self.cfg['ctde'] else []) + (native if self.cfg['native'] else ['--native-reward-coef', '0.0'])
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log('train %s g%02d' % (self.name, gen)); started = time.time()
            with log_path.open('w') as handle:
                code = subprocess.call(command, cwd=str(S), stdout=handle, stderr=subprocess.STDOUT)
            rows = self.rows(log_path)
            finite = bool(rows) and all(math.isfinite(float(v)) for row in rows for v in row.values() if isinstance(v, (int, float)) and not isinstance(v, bool))
            if code != 0 or not finite or not (model.is_file() and model.with_suffix('.npz').is_file()):
                return self.halt('stopped', 'training of g%02d failed (exit %s, %d rows, %s)' % (gen, code, len(rows), log_path)), []
            self.timing['train_s'] = round(time.time() - started, 1)
        return rows

    def evaluate(self, gen):
        out = self.root / ('eval_g%02d' % gen)
        if (out / 'summary.json').is_file():
            return
        log('eval %s g%02d' % (self.name, gen)); started = time.time()
        code = self.collect('evaluate', ['--mode', 'combat_after_muster', '--manifest', str(DEV_MANIFEST), '--start', '0', '--count', str(DEV_GAMES), '--group-size', '1', '--purpose', 'evaluation',
                                         '--greedy', '--weights', str(self.root / ('g%02d' % gen) / 'model.npz')], out, LOGS / self.name / ('g%02d_eval.log' % gen))
        if code == 0:
            self.timing['eval_s'] = round(time.time() - started)
            log('eval %s g%02d done: %d wins' % (self.name, gen, json.loads((out / 'summary.json').read_text())['wins']))
        else:
            self.state['eval_failed'].append(gen); self.save(); log('eval %s g%02d FAILED' % (self.name, gen))

    def generation(self, gen):
        marker = STATE / ('ARM_STOP_%s' % self.name)
        if marker.exists():
            return self.halt('stopped', 'watchdog: ' + marker.read_text().strip())
        sample = self.sample(gen)
        if sample is None:
            return
        rows = self.train(gen, sample)
        if not rows:
            return
        for row in rows:                                  # G-11 nests the critic metrics: flatten their numeric fields
            row.update({k: v for k, v in (row.get('ctde_value_metrics') or {}).items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
        keys = sorted({k for row in rows for k, v in row.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and k != 'epoch'})
        mean = {k: sum(row.get(k, 0.) for row in rows) / len(rows) for k in keys}
        first = {k: rows[0].get(k) for k in keys if any(k.startswith(x) for x in ('ctde_', 'native_'))}
        warnings = ['g%02d epoch %d approx_kl %.4f > 0.08' % (gen, r.get('epoch', 0), r['approx_kl']) for r in rows if r.get('approx_kl', 0.) > 0.08]
        warnings += ['g%02d epoch %d ctde_explained_variance %.3f < -0.5' % (gen, r.get('epoch', 0), r['ctde_explained_variance']) for r in rows if r.get('ctde_explained_variance') is not None and r['ctde_explained_variance'] < -0.5]
        self.curve[gen] = dict(gen=gen, first=(gen - 1) * OPENINGS, trajectories=sample['games'], wins=sample['wins'], sample_s=sample['seconds'], train_s=self.timing.get('train_s'),
                               epoch1=first, means=mean, warnings=warnings)
        self.state['warnings'] += warnings; self.state['last_gen'] = gen; self.save()
        log('train %s g%02d done: kl %.4f clip %s entropy %s ctde_ev %s native_coef %s%s' % (
            self.name, gen, mean.get('approx_kl', float('nan')), round(mean.get('per_unit_clip_fraction', mean.get('clip_fraction', 0.)), 3), round(mean.get('entropy', 0.), 3),
            mean.get('ctde_explained_variance'), mean.get('native_reward_coef'), (' | WARN ' + '; '.join(warnings)) if warnings else ''))


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--arm', required=True); a = parser.parse_args()
    if (STATE / 'STOP').exists() and 'time guard' not in (STATE / 'STOP.reason').read_text():
        raise SystemExit('STOP exists')
    arm = Arm(a.arm, GENS)
    (arm.root / 'arm.json').write_text(json.dumps(dict(name=a.arm, **config(a.arm), init=str(INIT), training_manifest=str(TRAIN_MANIFEST), development_manifest=str(DEV_MANIFEST),
                                                     generations=GENS, openings_per_generation=OPENINGS, group_size=GROUP, evaluate_at=list(EVAL_AT), sample_seed_rule='seed*100+g'), indent=1) + '\n')
    for gen in range(arm.state['last_gen'] + 1, GENS + 1):
        left = (GENS - gen + 1) * (arm.timing['sample_s'] + arm.timing['train_s']) + sum(arm.timing['eval_s'] for g in EVAL_AT if g >= gen)
        if not allowed(left):
            arm.halt('truncated', 'time guard'); break
        arm.generation(gen)
        if arm.state['status'] != 'running':
            break
        if gen in EVAL_AT:
            arm.evaluate(gen)
    for gen in (g for g in EVAL_AT if g <= arm.state['last_gen']):
        arm.evaluate(gen)
    if arm.state['status'] == 'running':
        missing = [g for g in EVAL_AT if not (arm.root / ('eval_g%02d' % g) / 'summary.json').is_file()]
        arm.state.update(status='done' if not missing else 'stopped', **({} if not missing else dict(reason='evaluations missing: %s' % missing))); arm.save()
    log('arm %s end: %s' % (a.arm, arm.state['status']))
    return 0 if arm.state['status'] == 'done' else 1


if __name__ == '__main__':
    sys.exit(main())
