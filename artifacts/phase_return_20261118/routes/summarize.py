"""Report first-stage route quality by invocation; cluster repeated scenarios across head seeds."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent / 'evaluation'
ARM = 'injured_parent_172'


def read(p):
    return json.loads(p.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def count_game(path):
    with gzip.open(path,'rt') as f:
        rows = [json.loads(line) for line in f]
    calls = defaultdict(list)
    for row in rows:
        if row['owner'] is not None:
            calls[row['invocation']].append(row)
    counts = Counter(games=1, invocations=len(calls))
    examples = {}
    for group in calls.values():
        first = group[0]
        assert first['started'] and all((r['owner'],r['target'])==(first['owner'],first['target']) for r in group)
        has_moved = False
        first_lower = None
        first_move = None
        for r in group:
            if 'phase_prior_accepted_move' in r:
                assert bool(r['phase_prior_accepted_move']) == has_moved
            d = r['route']
            assert (d is not None) == (r['owner_cd'] > 8)
            if d is None or has_moved:
                continue
            status = {True:'improved',False:'no_improving',None:'unknown'}[d['has_lower_route']]
            counts['pre_move_cold_decisions'] += 1
            counts['candidate_'+status] += 1
            if not d['legal_moves']:
                counts['candidate_no_legal_move'] += 1
            assert set(d['lower_moves']) <= set(d['legal_moves'])
            outcome = d['move_accepted']
            assert outcome == (r['owner_action'] in (2,3,4,5) and r['native_submissions'][r['owner']]=='accepted')
            if 'parent_owner_action' in r:
                counts['shadow_compared_cold'] += 1
                counts['shadow_cold_mismatch'] += int(r['parent_owner_action']!=r['owner_action'])
            if d['has_lower_route'] is True and first_lower is None:
                first_lower = r
            if outcome:
                first_move = r
                has_moved = True
                counts['cold_move_on_'+status] += 1
                counts['cold_move_displaced'] += int(d['displaced'] is True)
                counts['cold_move_displacement_unknown'] += int(d['displaced'] is None)
            label = status + ('_move' if outcome else '_stay')
            if label not in examples:
                examples[label] = dict(step=r['step'], inv=r['invocation'], owner=r['owner'],target=r['target'],
                    action=r['owner_action'],end=r['option_end'],route=d,before_sha256=r['before_sha256'])
        if first_lower is not None:
            d = first_lower['route']
            counts['calls_with_lower_route'] += 1
            counts['first_lower_opportunity_move'] += int(d['move_accepted'])
            counts['first_lower_opportunity_move_displaced'] += int(d['move_accepted'] and d['displaced'] is True)
            counts['first_lower_opportunity_chosen_lower'] += int(d['lower_move_accepted'])
            counts['first_lower_chosen_lower_displaced'] += int(d['lower_move_accepted'] and d['displaced'] is True)
            counts['first_lower_move_observed_lower'] += int(d['move_accepted'] and d['same_roster_observed_lower'] is True)
            counts['first_lower_chosen_lower_observed_lower'] += int(d['lower_move_accepted'] and d['same_roster_observed_lower'] is True)
            counts['first_lower_chosen_lower_observed_unknown'] += int(d['lower_move_accepted'] and d['same_roster_observed_lower'] is None)
            counts['ever_move_in_lower_route_call'] += int(first_move is not None)
            counts['ever_chosen_lower_in_lower_route_call'] += int(first_move is not None and first_move['route']['lower_move_accepted'])
        if first_move is not None:
            counts['moved_calls'] += 1
            phase = [r for r in group if r['step'] > first_move['step'] and r['owner_cd']<=8 and r['masks'][r['owner']][6+r['target']]]
            if phase:
                e = phase[0]
                label = ('first_explicit_bound' if e['owner_action']==6+e['target'] else
                         'first_stop' if e['owner_action']==1 else 'first_other')
                if label not in examples:
                    examples[label]=dict(inv=first['invocation'],owner=first['owner'],target=first['target'],
                        cold_move=dict(step=first_move['step'],action=first_move['owner_action'],cd=first_move['owner_cd'],
                                       route=first_move['route'],state=first_move['before_sha256']),
                        eligible=dict(step=e['step'],action=e['owner_action'],owner_cd=e['owner_cd'],
                                      owner_cd_after=e['owner_cd_after'],cooldown_reset=e['cooldown_reset'],
                                      bound_attack_reset=e['bound_attack_reset'],state=e['before_sha256']),
                        end=group[-1]['option_end'])
                counts['eligible_after_move'] += 1
                counts['eligible_after_displacement'] += int(first_move['route']['displaced'] is True)
                counts['any_reset_after_displacement'] += int(first_move['route']['displaced'] is True and any(
                    r['cooldown_reset'] is True for r in phase))
                counts['first_ready_reset_after_displacement'] += int(
                    first_move['route']['displaced'] is True and phase[0]['cooldown_reset'] is True)
                counts['reset_in_eligible_after_displacement'] += int(first_move['route']['displaced'] is True and any(
                    r['bound_attack_reset'] and r['native_submissions'][r['owner']]=='accepted' for r in phase))
    return counts, examples


def prefix_for_arm(arm):
    return arm.rsplit('_',1)[0] if arm != 'rule' else 'rule'


def interval(cs, numerator, denominator):
    rng = random.Random(7412)
    def rate(items):
        den = sum(x[denominator] for x in items)
        return sum(x[numerator] for x in items)/den if den else None
    samples = [rate(rng.choices(cs,k=len(cs))) for _ in range(4000)]
    finite = sorted(v for v in samples if v is not None)
    return dict(rate=rate(cs), lower=finite[int(len(finite)*.025)] if finite else None,
                upper=finite[min(len(finite)-1,int(len(finite)*.975))] if finite else None,
                bootstrap_samples_with_no_opportunity=len(samples)-len(finite))


def analyze(split, arm_filter=None):
    data = {}
    witnesses = {}
    if split == 'reference_development':
        paths = [(ARM, p.parent.name, p.parent/'trajectory.jsonl.gz',read(p)['observed_trajectory'])
                 for p in sorted((HERE/split).glob('*/verified.json'))]
        planned = 8
    else:
        planned = len(read(EVAL/f'{split}_manifest.json')['episodes'])
        paths = []
        for p in sorted((EVAL/'games'/split).glob('*/*/completed.json')):
            scene,arm=p.parent.name,p.parent.parent.name
            if arm=='rule':
                continue
            if arm_filter and arm not in arm_filter:
                continue
            receipt=read(p)
            attempt=p.parent/f"attempt-{receipt['attempt']}"
            result=read(attempt/'result.json')
            assert digest(attempt/'result.json')==receipt['result_sha256'] and result['arm']==arm and result['split']==split
            paths.append((arm,scene,attempt/'trajectory.jsonl.gz',result['trajectory_sha256']))
    for arm,scene,path,expected in paths:
        assert digest(path)==expected
        counts, examples=count_game(path)
        data.setdefault(arm,{})[scene]=counts
        arm_examples = witnesses.setdefault(arm,{})
        for name,row in examples.items():
            if name not in arm_examples:
                arm_examples[name]=dict(scene=scene,**row)
    assert data and all(len(cs)==planned for cs in data.values())
    if arm_filter:
        assert set(arm_filter)==set(data)
    by_group = defaultdict(lambda: defaultdict(Counter))
    for arm,scenes in data.items():
        for scene, cs in scenes.items():
            by_group[prefix_for_arm(arm)][scene].update(cs)
    stats = {}
    for group, scenes in by_group.items():
        pool = sum(scenes.values(),Counter())
        metrics = {
            'moved_given_first_lower':('first_lower_opportunity_move','calls_with_lower_route'),
            'chosen_lower_given_first_lower':('first_lower_opportunity_chosen_lower','calls_with_lower_route'),
            'observed_displacement_given_first_lower':('first_lower_opportunity_move_displaced','calls_with_lower_route'),
            'any_reset_given_confirmed_displacement':('any_reset_after_displacement','eligible_after_displacement'),
            'eligible_reset_given_confirmed_displacement':('reset_in_eligible_after_displacement','eligible_after_displacement')}
        stats[group] = dict(scenes=len(scenes),counts=pool,scene_clustered_intervals={
            k:interval(list(scenes.values()),*v) for k,v in metrics.items()})
    return dict(split=split,scene_count=planned,by_group=stats,by_arm_scene=data,examples=witnesses)


if __name__ == '__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('split',choices=('reference_development','development','fresh'))
    cli.add_argument('--arms',nargs='+')
    cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args()
    report=analyze(args.split,args.arms)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
