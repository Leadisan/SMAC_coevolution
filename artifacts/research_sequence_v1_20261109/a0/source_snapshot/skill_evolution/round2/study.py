"""Predeclared sequential Skill formation, calling and held-out validation."""
from __future__ import annotations
import argparse
import asyncio
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime as rt
from audit import compare, load_run, episode_trace
from features import TRAIN_FEATURES, FEATURE_NAMES
p = rt.p
SPLITS = {'smoke': (2, 150000), 'screen': (16, 151000),
          'replication': (24, 152000), 'final': (32, 153000)}


def sources():
    return {**p.frozen_sources(), **{str(q.relative_to(p.ROOT)): p.sha(q)
            for q in sorted(Path(__file__).parent.glob('*.py'))}}


def prepare(output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    cfg = p.load_config(5, 'protoss')
    cfg['unit_balance'] = 'native'
    manifests = {name: p.generate_manifest(cfg, n, seed) for name,(n,seed) in SPLITS.items()}
    groups = [e['sha256'] for m in manifests.values() for e in m['episodes']]
    seeds = [e['sc2_seed'] for m in manifests.values() for e in m['episodes']]
    assert len(groups) == len(set(groups)) and len(seeds) == len(set(seeds))
    old = p.ROOT/'artifacts/skill_evolution/pilot_v2_20261108'
    old_episodes = [e for name in ('smoke','development','holdout')
                    for e in p.read(old/(name+'.json'))['episodes']]
    assert not set(groups) & {e['sha256'] for e in old_episodes}
    assert not set(seeds) & {e['sc2_seed'] for e in old_episodes}
    protocol = {
        'version': 2, 'objective': 'paired complete-episode battle win rate',
        'environment': 'SMACv2 protoss native 5v5, 10gen_protoss, shared legal allied vision',
        'flags': p.FLAGS, 'candidates': rt.CANDIDATES,
        'opportunity': 'First baseline retreat with legal differing local AND global attack alternatives.',
        'local_scope': 'Only original retreating actors with a legal alternate attack; preserve all other actions and reserve baseline damage assignments.',
        'duration': 'At most declared controller steps (step_mul=8); finish early at underlying skill termination. No extension or actor replacement.',
        'continuation': 'Original adaptive controller with memory from actually selected allocator actions.',
        'opportunities_per_episode': 1, 'all_features': FEATURE_NAMES, 'training_features': TRAIN_FEATURES,
        'splits': {k: {'count': len(v['episodes']), 'sha256': v['sha256'], 'seed': SPLITS[k][1]}
                   for k,v in manifests.items()},
        'selection': 'Positive screen net wins required; rank net wins descending, lost wins ascending, fixed candidate insertion order.',
        'replication_gate': {'screen_net_min': 1, 'replication_net_min': 1, 'combined_net_min': 3,
                             'min_complete_feature_rows': 12, 'execution_failure_games_max': 0},
        'gate_interpretation': 'Exploratory repeat-gain filter, not a significance test or deployment promotion.',
        'fit': {'split': 'replication only', 'target': 'candidate_win_minus_base_win',
                'max_depth': 1, 'min_leaf_groups': 6, 'min_training_groups': 12,
                'select': 'predicted_gain_win > 0',
                'missing': 'Keep all outcomes in candidate comparisons; exclude incomplete feature rows from fitting; runtime falls back to BASE.'},
        'final': '32 sealed groups, BASE vs ALWAYS chosen candidate vs MODEL. Freeze model before unsealing. Calling benefit requires MODEL outperform BASE and ALWAYS.',
        'final_effect_claim': 'Report paired uncertainty and discordant counts; small positive differences alone are exploratory.',
        'smoke': '2 groups plain/base/all four candidates; plain/base complete observation-action-outcome identity and every candidate causal audit required.',
        'no_qualifier': 'Stop before fitting/final; retain negatives for RSI. Never relax gates in this study.',
        'evidence_kind': 'matched_observed_prefix_intention_to_treat',
        'teacher': 'off', 'default_policy_replacement': False,
        'source_hashes': sources(), 'prior_study': str(old),
    }
    p.write(output/'protocol.json', protocol)
    for name,m in manifests.items():
        p.write(output/(name+'.json'), m)
    for rel in protocol['source_hashes']:
        if rel.endswith('.py'):
            q = output/'source_snapshot'/rel
            q.parent.mkdir(parents=True, exist_ok=True)
            q.write_bytes((p.ROOT/rel).read_bytes())
    print(json.dumps({'prepared':str(output), 'max_games':236, 'source_files':len(protocol['source_hashes'])}))


def run(study, split, arm, output):
    study, output = Path(study).resolve(), Path(output).resolve()
    protocol = p.read(study/'protocol.json')
    if sources() != protocol['source_hashes']:
        raise RuntimeError('Frozen sources changed; create a new study.')
    manifest = p.read(study/(split+'.json'))
    p.validate_manifest(manifest)
    assert manifest['sha256'] == protocol['splits'][split]['sha256']
    model, model_path = None, study/'model/model.json'
    cid = arm if arm in rt.CANDIDATES else None
    if split != 'smoke':
        assert p.read(study/'smoke_identity.json')['status'] == 'complete'
        for smoke_cid in rt.CANDIDATES:
            smoke_audit = p.read(study/f'smoke_{smoke_cid}_comparison.json')
            assert smoke_audit['status'] == 'complete'
            assert smoke_audit['protocol_sha256'] == p.sha(study/'protocol.json')
    if split in ('replication','final'):
        selected = p.read(study/'selection.json')['selected']
        assert selected and arm in ('base',selected,'model')
    if split == 'final':
        assert p.read(study/'admission.json')['admitted']
        assert model_path.exists(), 'Freeze fitted model before final access'
        lock = p.read(study/'model/freeze.json')
        assert lock['model_sha256'] == p.sha(model_path)
    if arm == 'model':
        assert split == 'final'
        model = p.read(model_path)
        cid = model['candidate_id']
        assert cid == selected
        assert model['protocol_sha256'] == p.sha(study/'protocol.json')
        assert not set(model['training_groups']) & {e['sha256'] for e in manifest['episodes']}
    elif arm == 'plain':
        assert split == 'smoke'
    if arm != 'plain':
        p.skill_runtime.load_manager = lambda version='current': lambda **kwargs: rt.Manager(
            arm=arm, candidate_id=cid, model=model, **kwargs)
    old_write = p.runner.write_json
    def write_with_provenance(path, data):
        if Path(path).name == 'run.json':
            data = {**data, 'round2_experiment': {
                'arm':arm, 'candidate_id':cid, 'split':split,
                'protocol_sha256':p.sha(study/'protocol.json'), 'source_hashes':protocol['source_hashes'],
                'model_sha256':p.sha(model_path) if model else None}}
        old_write(path, data)
    p.runner.write_json = write_with_provenance
    args = p.runner.parser().parse_args(['run',*p.FLAGS,'--manifest',str(study/(split+'.json')),
        '--output-dir',str(output),'--sc2-path',str(p.ROOT/'StarCraftII')])
    result = asyncio.run(p.runner.evaluate(args,manifest,'adaptive-skill',output))
    if result['status'] != 'complete':
        raise RuntimeError(result['error'])


def comparisons(study,split,arms):
    results = {}
    for arm in arms:
        result = compare(study/split/'base', study/split/arm)
        p.write(study/f'{split}_{arm}_comparison.json',result)
        results[arm] = result
        print(json.dumps({'split':split,'arm':arm,**result['summary']}),flush=True)
    return results


def select(study,results):
    eligible = [cid for cid in rt.CANDIDATES if results[cid]['summary']['net_wins'] > 0]
    ranked = sorted(eligible,key=lambda c:(-results[c]['summary']['net_wins'],
                                          results[c]['summary']['lost_wins'],list(rt.CANDIDATES).index(c)))
    p.write(study/'selection.json', {'selected':ranked[0] if ranked else None,
        'ranking':ranked,'status':'selected_for_replication' if ranked else 'no_candidate_positive',
        'summaries':{k:v['summary'] for k,v in results.items()},
        'protocol_sha256':p.sha(study/'protocol.json')})


def admit(study,cid,result):
    selection = p.read(study/'selection.json')
    assert selection['selected'] == cid
    assert selection['protocol_sha256'] == result['protocol_sha256'] == p.sha(study/'protocol.json')
    assert result['candidate_id'] == cid
    assert Path(result['base']).resolve() == (study/'replication/base').resolve()
    assert Path(result['other']).resolve() == (study/'replication'/cid).resolve()
    screen = p.read(study/f'screen_{cid}_comparison.json')
    assert screen['protocol_sha256'] == result['protocol_sha256'] and screen['candidate_id'] == cid
    valid = [r for r in result['rows'] if rt.features_complete(r['features'])]
    checks = {'positive_screen':screen['summary']['net_wins'] > 0,
              'positive_replication':result['summary']['net_wins'] > 0,
              'combined_net_at_least_3':screen['summary']['net_wins']+result['summary']['net_wins'] >= 3,
              'enough_complete_feature_rows':len(valid) >= 12,
              'no_execution_failure_games':screen['summary']['execution_failure_games'] ==
                    result['summary']['execution_failure_games'] == 0}
    decision = {'admitted':all(checks.values()),'checks':checks,'candidate_id':cid,
                'replication_rows':len(result['rows']),'complete_feature_rows':len(valid),
                'excluded_training_groups':[r['group_id'] for r in result['rows'] if r not in valid],
                'protocol_sha256':p.sha(study/'protocol.json')}
    p.write(study/'admission.json',decision)
    return decision['admitted']


def fit_tree(rows,depth=0):
    node = {'gain_win':statistics.mean(r['delta_win'] for r in rows),'n_groups':len(rows),
            'groups':[r['group_id'] for r in rows]}
    if depth >= 1 or len(rows) < 12:
        return node
    def loss(rs):
        mean = statistics.mean(r['delta_win'] for r in rs)
        return sum((r['delta_win']-mean)**2 for r in rs)
    best,best_loss = None,loss(rows)
    for name in TRAIN_FEATURES:
        values = sorted({r['features'][name] for r in rows})
        for lo,hi in zip(values,values[1:]):
            t = (lo+hi)/2
            left = [r for r in rows if r['features'][name] <= t]
            right = [r for r in rows if r['features'][name] > t]
            if min(len(left),len(right)) < 6:
                continue
            error = loss(left)+loss(right)
            if error < best_loss-1e-12:
                best_loss,best = error,(name,t,left,right)
    if best:
        name,t,left,right = best
        node.update(feature=name,threshold=t,left=fit_tree(left,depth+1),right=fit_tree(right,depth+1))
    return node


def fit(study,cid):
    admission = p.read(study/'admission.json')
    assert admission['admitted'] and admission['candidate_id'] == cid
    assert admission['protocol_sha256'] == p.sha(study/'protocol.json')
    path = study/f'replication_{cid}_comparison.json'
    data = p.read(path)
    assert data['protocol_sha256'] == p.sha(study/'protocol.json')
    rows = [r for r in data['rows'] if rt.features_complete(r['features'])]
    assert len(rows) >= 12 and len({r['group_id'] for r in rows}) == len(rows)
    assert data['candidate_id'] == cid
    replication_groups = {e['sha256'] for e in p.read(study/'replication.json')['episodes']}
    assert {r['group_id'] for r in rows} <= replication_groups
    tree = fit_tree(rows)
    model = {'version':2,'candidate_id':cid,'protocol_sha256':p.sha(study/'protocol.json'),
             'features':TRAIN_FEATURES,'target':'candidate_win_minus_base_win',
             'training_groups':[r['group_id'] for r in rows],'dataset_sha256':p.sha(path),
             'tree':tree,'status':'fitted_not_final_validated'}
    p.write(study/'model/model.json',model)
    source = '# Generated frozen score; missing features must fall back to BASE.\ndef score(x):\n'+p.export_tree(tree)
    (study/'model/router_export.py').write_text(source)
    namespace = {}
    exec(compile(source,'router_export.py','exec'),namespace)
    assert all(namespace['score'](r['features']) == p.predict(tree,r['features']) for r in rows)
    selected = [r for r in rows if p.predict(tree,r['features']) > 0]
    p.write(study/'model/fit_report.json',{'training_groups':len(rows),'selected_groups':len(selected),
        'in_sample_selected_net_wins':sum(r['delta_win'] for r in selected),
        'export_identity':True,'claim':'training reuse; final complete games still required'})
    p.write(study/'model/freeze.json',{'model_sha256':p.sha(study/'model/model.json'),
        'export_sha256':p.sha(study/'model/router_export.py')})


def final_calling_comparison(study,cid,results):
    always, model = load_run(study/'final'/cid), load_run(study/'final/model')
    assert always['manifest'] == model['manifest']
    pairs, selected_identity = [], 0
    for a,m,decision in zip(always['episodes'],model['episodes'],results['model']['pairs']):
        assert a['scenario_sha256'] == m['scenario_sha256'] == decision['group_id']
        if decision['selected_candidate']:
            at,mt = episode_trace(always,a['episode']),episode_trace(model,m['episode'])
            assert at['observations'] == mt['observations'] and at['steps'] == mt['steps']
            selected_identity += 1
        pairs.append({'group_id':a['scenario_sha256'],'episode':a['episode'],
            'always':a['outcome'],'model':m['outcome'],
            'delta_win':int(m['outcome']=='win')-int(a['outcome']=='win')})
    good,bad = sum(r['delta_win']>0 for r in pairs),sum(r['delta_win']<0 for r in pairs)
    n,d = len(pairs),good+bad
    exact = min(1.,2*sum(math.comb(d,i) for i in range(min(good,bad)+1))/2**d) if d else 1.
    p.write(study/'final_model_vs_always.json',{'n_pairs':n,'pairs':pairs,
        'gained_wins':good,'lost_wins':bad,'net_wins':good-bad,'paired_win_difference':(good-bad)/n,
        'exact_mcnemar_p':exact,'selected_full_trajectory_identity_games':selected_identity,
        'calling_point_estimate_positive_against_both':good>bad and results['model']['summary']['net_wins']>0,
        'note':'Paired terminal comparison, not a common-intervention-prefix label. Positive small-sample point estimates alone do not establish a stable gain.'})


def batch(study,stage):
    study = Path(study).resolve()
    logs = study/'logs'
    logs.mkdir(exist_ok=True)
    if stage == 'smoke':
        arms = ['plain','base',*rt.CANDIDATES]
    elif stage == 'screen':
        p.read(study/'smoke_identity.json')
        for cid in rt.CANDIDATES:
            p.read(study/f'smoke_{cid}_comparison.json')
        arms = ['base',*rt.CANDIDATES]
    else:
        cid = p.read(study/'selection.json')['selected']
        if not cid:
            print('STOP: no positive screening candidate; no fit or final evaluation.',flush=True)
            return
        if stage == 'final' and not p.read(study/'admission.json')['admitted']:
            print('STOP: independent replication gate failed; no fit or final evaluation.',flush=True)
            return
        arms = ['base',cid] + (['model'] if stage=='final' else [])
    for arm in arms:
        check = subprocess.run(['pgrep','-x','SC2_x64'],capture_output=True,text=True)
        if check.returncode != 1:
            raise RuntimeError('SC2 process exists or process check failed; do not mix concurrent studies.')
        name = stage+'_'+arm
        print(f'START {name}',flush=True)
        start = time.monotonic()
        with (logs/(name+'.log')).open('x') as log:
            result = subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'run',
                '--study',str(study),'--split',stage,'--arm',arm,'--output',str(study/stage/arm)],
                stdout=log,stderr=subprocess.STDOUT)
        print(f'END {name} exit={result.returncode} seconds={time.monotonic()-start:.1f}',flush=True)
        if result.returncode:
            raise RuntimeError(f'{name} failed; inspect {logs/(name+".log")}')
    if stage == 'smoke':
        identity = compare(study/'smoke/plain',study/'smoke/base',identity=True)
        p.write(study/'smoke_identity.json',identity)
    results = comparisons(study,stage,[a for a in arms if a not in ('base','plain')])
    if stage == 'screen':
        select(study,results)
    if stage == 'replication' and admit(study,cid,results[cid]):
        fit(study,cid)
    if stage == 'final':
        final_calling_comparison(study,cid,results)
    print(f'STAGE COMPLETE {stage}',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command',required=True)
    q = sub.add_parser('prepare'); q.add_argument('--output',required=True,type=Path)
    q = sub.add_parser('run')
    q.add_argument('--study',required=True,type=Path); q.add_argument('--output',required=True,type=Path)
    q.add_argument('--split',required=True,choices=SPLITS)
    q.add_argument('--arm',required=True,choices=('plain','base',*rt.CANDIDATES,'model'))
    q = sub.add_parser('batch'); q.add_argument('--study',required=True,type=Path)
    q.add_argument('--stage',required=True,choices=SPLITS)
    a = parser.parse_args()
    if a.command=='prepare': prepare(a.output)
    elif a.command=='run': run(a.study,a.split,a.arm,a.output)
    elif a.command=='batch': batch(a.study,a.stage)


if __name__ == '__main__':
    main()
