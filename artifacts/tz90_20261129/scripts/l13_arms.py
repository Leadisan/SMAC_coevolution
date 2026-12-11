"""Work order #L-13: data-driven PPO arm runner (resumable).  l13_arms.py --arm NAME
  p_g22_ctde_nat_s<seed> | p_g22_obs_sparse_s<seed>   Protoss from g22: 16 gens x (200 openings x 2) of ppo_train_nat positions 5600..8799,
                                                   evals nat1[0:1000] at g08/g16 and sh1[0:600] at g16
  z_ctde_strong_s<seed>                             Zerg from L-12 m_ctde_native_s<seed>/g12: 24 more gens (g13..g36) x 400 on
                                                   z_ppo_train_12k positions 2400..7199, evals z_dev12 at g18/g24/g30/g36
--sample-seed = seed*100 + g (g = checkpoint index), --require-ctde-state, --ratio-mode per_agent --group-baseline 0.5
--kl-coef 0 --entropy-coef 0.003 --epochs 4 --batch-size 8; native arms anneal --generation (k-1) with --native-step-only.
Non-finite metric / illegal action halts the arm; approx_kl > 0.08, per_unit_clip_fraction > 0.45 or ctde EV < -0.5 warns."""
import argparse, json, math, os, subprocess, sys, time
from pathlib import Path

TZ = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129'); RS = TZ.parents[1]; S = RS / 'artifacts/protoss95_glm_20261125'
L13 = TZ / 'scripts'; STATE = L13 / 'l13_state'; ROOT = S / 'rl_v4/runs/l13_push'; L12R = S / 'rl_v4/runs/l12_g11_stageA'; LOGS = TZ / 'logs/l13_arms'
SC2PY = RS / 'SMAC_skills/sc2_skill_adapter/.venv/bin/python'; LEARNER = RS.parent / 'miniconda3/envs/competition/bin/python'
T0 = int(os.environ.get('L13_T0', 0)); WRAP_UP_S = 6.95 * 3600; OPENINGS, GROUP = 200, 2


def spec(name):
    seed = int(name.rsplit('_s', 1)[1])
    if name.startswith('p_g22_'):
        treat = 'ctde_nat' in name
        return dict(race='protoss', seed=seed, init=S / 'rl_v3/runs/ppo_s3_f/g22/model.pt', manifest=S / 'trials/manifests/ppo_train_nat.json', offset=5600, gens=16, g0=0,
                    ctde=treat, lr='1.5e-4', ctde_extra=['--ctde-warmup-epochs', '3', '--ctde-hidden', '128'], native=dict(coef='1.0', anneal=12) if treat else None,
                    evals=[(8, 'nat1', S / 'trials/manifests/nat1.json', 1000), (16, 'nat1', S / 'trials/manifests/nat1.json', 1000), (16, 'sh1', S / 'trials/manifests/sh1.json', 600)])
    return dict(race='zerg', seed=seed, init=L12R / ('m_ctde_native_s%d' % seed) / 'g12/model.pt', manifest=TZ / 'manifests/z_ppo_train_12k.json', offset=2400, gens=24, g0=12,
                ctde=True, lr='2e-4', ctde_extra=[], native=dict(coef='2.0', anneal=20), evals=[(g, 'z_dev12', TZ / 'manifests/z_dev12.json', 600) for g in (18, 24, 30, 36)])


def log(message):
    line = '%s +%d:%02d:%02d %s' % (time.strftime('%T'), elapsed() // 3600, elapsed() // 60 % 60, elapsed() % 60, message)
    print(line, flush=True)
    with (TZ / 'logs/l13_arms_driver.log').open('a') as handle:
        handle.write(line + '\n')


def elapsed():
    return int(time.time() - T0


) if False else int(time.time() - T0)


def allowed(seconds):
    marker = STATE / 'STOP'
    if not marker.exists():
        return True
    reason = (STATE / 'STOP.reason').read_text() if (STATE / 'STOP.reason').exists() else 'STOP'
    return 'time guard' in reason and elapsed() + seconds <= WRAP_UP_S


class Arm:
    def __init__(self, name):
        self.name, self.c = name, spec(name)
        self.root = ROOT / name; self.root.mkdir(parents=True, exist_ok=True)
        self.state_file = self.root / 'arm_state.json'
        self.state = json.loads(self.state_file.read_text()) if self.state_file.is_file() else dict(status='running', warnings=[], eval_failed=[])
        self.curve_file = self.root / 'curve.jsonl'
        self.curve = {row['gen']: row for row in map(json.loads, self.curve_file.read_text().splitlines())} if self.curve_file.is_file() else {}
        self.state['last_gen'] = max([self.c['g0']] + [g for g, row in self.curve.items() if row.get('train')])
        self.timing = dict(sample_s=190., train_s=45., eval_s=260.)
        self.save()

    def save(self):
        self.state_file.write_text(json.dumps(self.state, indent=1) + '\n')
        self.curve_file.write_text(''.join(json.dumps(self.curve[g]) + '\n' for g in sorted(self.curve)))

    def halt(self, status, reason):
        self.state.update(status=status, reason=reason); self.save(); log('ARM %s %s: %s' % (self.name, status.upper(), reason))

    def collect(self, tool, argv, out, log_path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open('a') as handle:
            return subprocess.call([str(SC2PY), str(L13 / 'l13_collect.py'), '--tool', tool, '--race', self.c['race']] + argv + ['--output', str(out)], cwd=str(TZ), stdout=handle, stderr=subprocess.STDOUT)

    def sample(self, g, k):
        out = self.root / ('g%02d' % g) / 'sample'
        if not (out / 'summary.json').is_file():
            weights = (self.root / ('g%02d' % (g - 1)) / 'model.npz') if k > 1 else self.c['init'].with_suffix('.npz')
            log('sample %s g%02d' % (self.name, g)); started = time.time()
            code = self.collect('rollout', ['--mode', 'combat_after_muster', '--manifest', str(self.c['manifest']), '--start', str(self.c['offset'] + (k - 1) * OPENINGS), '--count', str(OPENINGS),
                                            '--group-size', str(GROUP), '--sample-seed', str(self.c['seed'] * 100 + g), '--purpose', 'training', '--require-ctde-state', '--weights', str(weights)],
                                out, LOGS / self.name / ('g%02d_sample.log' % g))
            if code != 0 or not (out / 'summary.json').is_file():
                return self.halt('stopped', 'sampling of g%02d incomplete' % g)
            self.timing['sample_s'] = round(time.time() - started)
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

    def train(self, g, k):
        folder = self.root / ('g%02d' % g); model = folder / 'model.pt'; log_path = LOGS / self.name / ('g%02d_train.log' % g)
        if model.is_file() and model.with_suffix('.npz').is_file():
            return self.rows(log_path) if log_path.is_file() else []
        previous = (self.root / ('g%02d' % (g - 1)) / 'model.pt') if k > 1 else self.c['init']
        nat = self.c['native']
        extra = ['--critic-mode', 'ctde_state', '--ctde-lr', '3e-4', '--value-clip', '0.2'] + self.c['ctde_extra'] if self.c['ctde'] else ['--critic-mode', 'obs']
        extra += ['--native-reward-coef', nat['coef'], '--native-reward-end-coef', '0.0', '--native-anneal-generations', str(nat['anneal']), '--generation', str(k - 1), '--native-step-only'] if nat else ['--native-reward-coef', '0.0']
        command = [str(LEARNER), '-m', 'rl_v4.ppo_train', '--race', self.c['race'], '--checkpoint', str(previous), '--shards', str(folder / 'sample'), '--output', str(model), '--seed', str(self.c['seed']),
                   '--ratio-mode', 'per_agent', '--group-baseline', '0.5', '--kl-coef', '0.0', '--entropy-coef', '0.003', '--lr', self.c['lr'], '--epochs', '4', '--batch-size', '8', '--device', 'cuda:0'] + extra
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log('train %s g%02d' % (self.name, g)); started = time.time()
        with log_path.open('w') as handle:
            code = subprocess.call(command, cwd=str(S), stdout=handle, stderr=subprocess.STDOUT)
        rows = self.rows(log_path)
        finite = bool(rows) and all(math.isfinite(float(v)) for row in rows for v in row.values() if isinstance(v, (int, float)) and not isinstance(v, bool))
        if code != 0 or not finite or not (model.is_file() and model.with_suffix('.npz').is_file()):
            return self.halt('stopped', 'training of g%02d failed (exit %s, %d rows, %s)' % (g, code, len(rows), log_path)), []
        self.timing['train_s'] = round(time.time() - started, 1)
        return rows

    def evaluate(self, g, name, manifest, count):
        out = self.root / ('eval_%s_g%02d' % (name, g))
        if (out / 'summary.json').is_file():
            return
        log('eval %s %s g%02d' % (self.name, name, g)); started = time.time()
        code = self.collect('evaluate', ['--mode', 'combat_after_muster', '--manifest', str(manifest), '--start', '0', '--count', str(count), '--group-size', '1', '--purpose', 'evaluation',
                                         '--greedy', '--weights', str(self.root / ('g%02d' % g) / 'model.npz')], out, LOGS / self.name / ('%s_g%02d_eval.log' % (name, g)))
        if code == 0:
            self.timing['eval_s'] = round(time.time() - started)
            log('eval %s %s g%02d: %d wins' % (self.name, name, g, json.loads((out / 'summary.json').read_text())['wins']))
        else:
            self.state['eval_failed'].append('%s_g%02d' % (name, g)); self.save(); log('eval %s %s g%02d FAILED' % (self.name, name, g))

    def generation(self, g, k):
        marker = STATE / ('ARM_STOP_%s' % self.name)
        if marker.exists():
            return self.halt('stopped', 'watchdog: ' + marker.read_text().strip())
        sample = self.sample(g, k)
        if sample is None:
            return
        rows = self.train(g, k)
        if not rows:
            return
        for row in rows:                                  # G-11 nests the critic metrics: flatten their numeric fields
            row.update({a: v for a, v in (row.get('ctde_value_metrics') or {}).items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
        keys = sorted({a for row in rows for a, v in row.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and a != 'epoch'})
        mean = {a: sum(row.get(a, 0.) for row in rows) / len(rows) for a in keys}
        first = {a: rows[0].get(a) for a in keys if a.startswith(('ctde_', 'native_'))}
        warn = ['g%02d ep%d approx_kl %.4f > 0.08' % (g, r.get('epoch', 0), r['approx_kl']) for r in rows if r.get('approx_kl', 0.) > 0.08]
        warn += ['g%02d ep%d per_unit_clip_fraction %.3f > 0.45' % (g, r.get('epoch', 0), r['per_unit_clip_fraction']) for r in rows if r.get('per_unit_clip_fraction', 0.) > 0.45]
        warn += ['g%02d ep%d ctde_explained_variance %.3f < -0.5' % (g, r.get('epoch', 0), r['ctde_explained_variance']) for r in rows if r.get('ctde_explained_variance') is not None and r['ctde_explained_variance'] < -0.5]
        self.curve[g] = dict(gen=g, k=k, first_position=self.c['offset'] + (k - 1) * OPENINGS, trajectories=sample['games'], wins=sample['wins'], sample_s=sample['seconds'], train_s=self.timing.get('train_s'),
                             epoch1=first, means=mean, warnings=warn, replay=rows[0].get('replay'))
        self.state['warnings'] += warn; self.state['last_gen'] = g; self.save()
        log('train %s g%02d: kl %.4f clip %s entropy %s ctde_ev %s native %s%s' % (self.name, g, mean.get('approx_kl', float('nan')), round(mean.get('per_unit_clip_fraction', 0.), 3), round(mean.get('entropy', 0.), 3),
            mean.get('ctde_explained_variance'), mean.get('native_reward_coef'), (' | WARN ' + '; '.join(warn)) if warn else ''))


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--arm', required=True); a = parser.parse_args()
    if (STATE / 'STOP').exists() and 'time guard' not in (STATE / 'STOP.reason').read_text():
        raise SystemExit('STOP exists')
    arm = Arm(a.arm); c = arm.c
    (arm.root / 'arm.json').write_text(json.dumps(dict(name=a.arm, init=str(c['init']), manifest=str(c['manifest']), first_position=c['offset'], generations=c["gens"], g0=c['g0'], lr=c['lr'], ctde=c['ctde'], native=c['native']), indent=1) + '\n')
    for k in range(arm.state['last_gen'] - c['g0'] + 1, c['gens'] + 1):
        g = c['g0'] + k
        left = (c['gens'] - k + 1) * (arm.timing['sample_s'] + arm.timing['train_s']) + sum(arm.timing['eval_s'] for e, n, m, cnt in c['evals'] if e >= g)
        if not allowed(left):
            arm.halt('truncated', 'time guard'); break
        arm.generation(g, k)
        if arm.state['status'] != 'running':
            break
        for e, name, manifest, count in c['evals']:
            if e == g:
                arm.evaluate(g, name, manifest, count)
    for e, name, manifest, count in c['evals']:
        if e <= arm.state['last_gen']:
            arm.evaluate(e, name, manifest, count)
    if arm.state['status'] == 'running':
        missing = ['%s_g%02d' % (n, e) for e, n, m, cnt in c['evals'] if not (arm.root / ('eval_%s_g%02d' % (n, e)) / 'summary.json').is_file()]
        arm.state.update(status='done' if not missing else 'stopped', **({} if not missing else dict(reason='evaluations missing: %s' % missing))); arm.save()
    log('arm %s end: %s' % (a.arm, arm.state['status']))
    return 0 if arm.state['status'] == 'done' else 1


if __name__ == '__main__':
    sys.exit(main())
