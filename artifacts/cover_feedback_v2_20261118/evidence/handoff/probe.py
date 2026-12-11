"""Native, development-only, single-window causal intervention at a frozen observed handoff."""
import argparse
import asyncio
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'smacv2')]
from hierarchical_coevolution.study import FLAGS, PlanManager, check_sources, read, runner, sha, skill_runtime, write
from hierarchical_coevolution.runtime import choose, observable_features
from bridge import policy
from bridge.config import digest
from bridge.scenarios import validate_manifest

ORIGINAL = ROOT / 'artifacts/coevolution_start_v2_20261116'
HANDOFF = {1: 32, 2: 44, 4: 48, 6: 24}
ORIGINAL_CHOICES = {1: 'adaptive_balanced', 2: 'adaptive_defensive', 4: 'adaptive_defensive', 6: 'adaptive_balanced'}
TERMS = ('switch', 'continue')
CONTRACT = HERE / 'contract.json'


def serial(value):
    if value is None or isinstance(value, (str, float, int, bool)):
        return value
    if isinstance(value, dict):
        if all(isinstance(k, str) for k in value):
            return {k: serial(v) for k, v in value.items()}
        return {'_mapping': sorted([[serial(k), serial(v)] for k, v in value.items()], key=lambda row: repr(row[0]))}
    if isinstance(value, list):
        return [serial(x) for x in value]
    if isinstance(value, tuple):
        return {'_tuple': [serial(x) for x in value]}
    if isinstance(value, (set, frozenset)):
        return {'_set': sorted((serial(x) for x in value), key=repr)}
    raise TypeError(type(value).__name__)


def controller_state(pm):
    return {'wrapper': {k: serial(v) for k, v in vars(pm).items() if k != 'manager'},
            'manager': serial(vars(pm.manager))}


def make_contract():
    protocol = check_sources(ORIGINAL)
    manifest = read(ORIGINAL / 'development.json')
    validate_manifest(manifest)
    assert manifest['sha256'] == protocol['splits']['development']['sha256']
    plan_sha = sha(ORIGINAL / 'plans/initial.json')
    assert plan_sha == read(ORIGINAL / 'plans/initial_freeze.json')['sha256']
    return {'scope': 'Four historical development handoff boundaries selected before probe; diagnostic only.',
            'conditions': {'switch': 'Run original B unchanged.',
                           'continue': 'At the recorded max_steps boundary of an active-history CoverRetreat, clear only the expiry and extend max_steps by four. Retain all role, target, move and streak memory. Native early exits still apply. At the next exit restore the original four-step B controller.'},
            'original_payload_episode_label': 'Single-record manifests preserve scenario records and seeds; build_request gets original development episode label.',
            'controller_check': 'Serialize complete baseline PlanManager and original SkillManager vars before every decision through branch; record full state at branch. Probe configuration and clocks are not controller inputs.',
            'cases': {str(e): {'handoff': t, 'original_choice': ORIGINAL_CHOICES[e], 'scenario_sha256': manifest['episodes'][e-1]['sha256'],
                               'sc2_seed': manifest['episodes'][e-1]['sc2_seed']} for e, t in HANDOFF.items()},
            'plan_sha256': plan_sha, 'source_hashes': protocol['execution_source_hashes'],
            'development_manifest_sha256': manifest['sha256'], 'probe_py_sha256': sha(__file__)}


def run(episode, condition):
    frozen = read(CONTRACT)
    assert frozen == make_contract()
    t_branch = HANDOFF[episode]
    path = HERE / f'D{episode}-S{t_branch}' / condition
    path.parent.mkdir(exist_ok=True)
    manifest = read(ORIGINAL / 'development.json')
    manifest['episodes'] = [manifest['episodes'][episode-1]]
    manifest['sha256'] = digest({k: v for k, v in manifest.items() if k != 'sha256'})
    validate_manifest(manifest)
    args = runner.parser().parse_args(['run', *FLAGS, '--manifest', str(ORIGINAL / 'development.json'),
                                       '--output-dir', str(path), '--sc2-path', str(ROOT/'StarCraftII')])
    base = skill_runtime.load_manager('current')
    original_build = policy.build_request

    def indexed_request(env, data, model, run_index, *args, **kwargs):
        assert run_index == 1
        return original_build(env, data, model, episode, *args, **kwargs)

    policy.build_request = indexed_request

    class ProbeManager(PlanManager):
        def step(self, payload, n_agents):
            nonlocal step_no, extension_open
            t = step_no
            step_no += 1
            m = self.manager
            log = {'decision': t}
            if t <= t_branch:
                state = controller_state(self)
                log['controller_before_sha256'] = digest(state)
                if t == t_branch:
                    write(path / 'controller_at_branch.json', state)
            if t == t_branch:
                assert self.pending and self.choice == 'cover_retreat'
                assert m.current_skill == 'cover_retreat' and m.termination_reason == 'max_steps'
                assert m.elapsed_steps == m.max_steps == 4
                choice, rule = choose(self.plan, observable_features(payload, n_agents))
                assert choice == ORIGINAL_CHOICES[episode]
                log.update(requested_choice=choice, original_rule_index=rule, condition=condition)
                if condition == 'continue':
                    self.pending = False
                    m.termination_reason = None
                    m.max_steps = m.elapsed_steps + 4
                    m.mode_remaining = 4
                    extension_open = True
            actions, telemetry = super().step(payload, n_agents)
            if extension_open:
                assert self.choice == m.current_skill == 'cover_retreat'
                if m.termination_reason:
                    log['extension_exit_reason'] = m.termination_reason
                    m.max_steps = 4
                    extension_open = False
                assert t < t_branch + 4
            telemetry['handoff_probe'] = log
            return actions, telemetry

    step_no, extension_open = 0, False
    skill_runtime.load_manager = lambda version='current': lambda **kw: ProbeManager(
        base, arm='B', plan=read(ORIGINAL/'plans/initial.json'), plan_sha256=frozen['plan_sha256'], **kw)
    result = asyncio.run(runner.evaluate(args, manifest, 'adaptive-skill', path))
    assert result['status'] == 'complete' and result['completed_episodes'] == 1 and step_no > t_branch
    assert (path/'controller_at_branch.json').is_file()
    write(path/'probe_identity.json', {'episode_in_original': episode, 'handoff_step': t_branch,
          'condition': condition, 'contract_file_sha256': sha(CONTRACT), 'probe_py_sha256': sha(__file__),
          'summary_file_sha256': sha(path/'summary.json')})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--freeze', action='store_true')
    p.add_argument('--episode', type=int, choices=HANDOFF)
    p.add_argument('--condition', choices=TERMS)
    args = p.parse_args()
    if args.freeze:
        write(CONTRACT, make_contract())
    else:
        if not args.episode or not args.condition:
            p.error('episode and condition required')
        run(args.episode, args.condition)
