"""Freeze the prospective P1 route test, including scenarios and decision thresholds."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = HERE.parents[2]
PREVIOUS = ROOT / 'artifacts/closed_loop_step1_20261119'
LEARN = STUDY / 'learning'
NATIVE = ROOT / 'SMAC_skills/sc2_skill_adapter/.venv/bin/python'
BASE = ROOT / 'artifacts/skill_training_20261118/learning/guided/seed-172/checkpoints/v8.json'
CONTRACT = ROOT / 'artifacts/skill_training_20261118/model/contract.json'
PHASE = ROOT / 'artifacts/phase_return_20261118'
sys.path[:0] = [str(ROOT / 'SMAC_skills/sc2_skill_adapter'), str(ROOT)]
from bridge.scenarios import generate_manifest, validate_manifest

BASELINES = ('parent', 'human', 'strong')
SEEDS = (171, 172, 173)
SPLITS = {'development': (77621011, 8), 'fresh': (77631211, 48)}
KINDS = (*BASELINES, 'control', 'revised')

def now():
    return datetime.now(timezone.utc).isoformat()

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def write(path, data):
    with Path(path).open('x') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')

def actor_seeds(kind):
    return (172,) if kind in BASELINES else SEEDS

def arms(kinds=KINDS):
    return [f'{k}_{s}' for k in kinds for s in actor_seeds(k)]

def checkpoint(arm):
    kind, seed = arm.split('_')
    return BASE if kind in BASELINES else LEARN / kind / f'seed-{seed}' / 'policy.json'

def prepare():
    prior_files = read(PREVIOUS / 'evaluation/historical_manifests.json')
    for name in ('development_manifest.json', 'fresh_manifest.json'):
        p = PREVIOUS / 'evaluation' / name
        prior_files[str(p.relative_to(ROOT))] = sha(p)
    for s in SEEDS:
        p = PREVIOUS / 'learning' / f'manifest-{s}.json'
        prior_files[str(p.relative_to(ROOT))] = sha(p)
    seeds, hashes = set(), set()
    for name, digest in prior_files.items():
        path = ROOT / name
        assert sha(path) == digest, name
        m = read(path)
        validate_manifest(m)
        seeds.update(e['sc2_seed'] for e in m['episodes'])
        hashes.update(e['sha256'] for e in m['episodes'])
    write(HERE / 'prior_manifests.json', prior_files)
    history = dict(files=len(prior_files), distinct_sc2_seeds=len(seeds), distinct_scenario_configs=len(hashes))
    env = read(PREVIOUS / 'evaluation/development_manifest.json')['env_args']
    def independent(m):
        validate_manifest(m)
        se = {e['sc2_seed'] for e in m['episodes']}
        ha = {e['sha256'] for e in m['episodes']}
        assert len(se) == len(ha) == len(m['episodes']) and not (se & seeds or ha & hashes)
        seeds.update(se)
        hashes.update(ha)
    train = {}
    for s in SEEDS:
        m = generate_manifest(env, 140, 66013100 + (s - 171) * 1000)
        independent(m)
        train[str(s)] = m['sha256']
    splits = {}
    for label, (master, size) in SPLITS.items():
        m = generate_manifest(env, size, master)
        independent(m)
        p = HERE / f'{label}_manifest.json'
        write(p, m)
        splits[label] = dict(n=size, master=master, sha256=sha(p), scenario_manifest_sha256=m['sha256'])
    write(HERE / 'protocol.json', dict(utc=now(), prior=history, nonoverlap_train_manifest_sha256=train,
        splits=splits, arms=arms(), actor_seed_selection='All three fixed heads per learning condition on the common parent, equal training budgets. Greedy native play; P1 max hp+shield ratio .8, existing bindings and <=4 steps.',
        rule_choice='Development only: maximize pooled joint actual decrease & explicit return / all first eligible opportunities; then maximize actual decrease / all first eligible opportunities; then prefer existing human minimum-exposure heuristic. If denominator zero rank below coverage, both zero -> human. Freeze before fresh play.',
        short='First pre-accepted-cold-movement decision per invocation with at least one legal strict predicted exposure reduction and cooldown>8. Unknown exposure after death/visible-roster change stays in denominator. Require an accepted move, actual displacement and fewer enemies covering owner at the next observation on same enemy roster, then within same call on a later ready/legal step explicit action to bound enemy, accepted with observed cooldown reset. Reset alone does not establish a hit on this enemy.',
        safety='Relative effective hp at opportunity opening, same unit at +4th simulation decision observation (including the chosen action), clipped to terminal. Loss=max(0,start_fraction-end_fraction), death=end_fraction==0. Denominator = all first eligible opportunities, even if option exits earlier.',
        reports='Primary joint, actual lower, valid exposure, returns with legal-ready opportunity, accepted explicit submission, cooldown reset, health and deaths, all-scene complete wins incl zero invocation, individual seed and gained/lost, basic support and matched first route divergence per game.',
        uncertainty='20,000 bootstrap resamples of entire paired scenes with all arm replicates; 95% percentile intervals; pooled window counts for behavior, equal weight for the three heads within each whole-game scene. Same base reused. Report finite replications when ratios lack denominator.',
        gates={'joint_minus_selected_rule_lower95_must_exceed':0.0,'actual_lower_minus_selected_rule_lower95_min':-0.05,'deaths_minus_selected_rule_upper95_max':0.03,'loss_minus_selected_rule_upper95_max':0.03,'win_minus_parent_and_selected_rule_lower95_must_exceed':0.0},
        decision='Competence = all 4 prespecified local tests pass. Admission = competence plus win gain lower 95% strictly greater than zero against both manual reference and parent. Report every seed; no post hoc training seed or benchmark replacement. With insufficient precision, mark unconfirmed. 48 independent fresh games per checkpoint is preliminary.',
        integrity='Seal sources for development runs; all model hashes + development rule selection + actual train manifest hashes required before explicit fresh authorization. No fresh trajectories are shown to GLM.'))

if __name__ == '__main__':
    prepare()
