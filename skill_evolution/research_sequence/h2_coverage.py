"""Read-only joint-event coverage from used BASE logs; no outcome selection.

Select A as the lowest-ID cooldown_kite proposal actor and B as the fixed
shot_commit actor, at a common BASE frame. This previews a single-A variant;
it does not validate a composite executor or measure counterfactual benefit.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
SOURCES = (
    ('round3_screen_32', 'primary', 'artifacts/skill_evolution/round3_v1_20261109/screen/base'),
    ('a0_repair_fresh_16', 'primary', 'artifacts/research_sequence_v1_20261109/a0/fresh/base'),
    ('a0_acceptance_v1_fresh_8', 'supplemental', 'artifacts/skill_behavior_acceptance_v1_20261109/fresh/base'),
)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def events(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def summary(groups):
    frames = [frame for group in groups for frame in group['joint_frames']]
    first = [group['first_anchor'] for group in groups if group['first_anchor'] is not None]
    steps = [row['step'] for row in first]
    return {
        'independent_scenarios': len(groups), 'covered_scenarios': len(first),
        'coverage_fraction': len(first)/len(groups) if groups else None,
        'joint_frames': len(frames),
        'first_anchor_step': {'min':min(steps), 'median':statistics.median(steps), 'max':max(steps)} if steps else None,
        'first_anchor_step_histogram': dict(sorted(Counter(steps).items())),
        'first_anchor_type_pairs': dict(Counter(row['a_type']+' / '+row['b_type'] for row in first)),
        'first_anchors_with_multiple_original_a_actors': sum(len(row['original_a_actors'])>1 for row in first),
        'joint_frames_with_multiple_original_a_actors': sum(len(row['original_a_actors'])>1 for row in frames),
        'first_anchors_with_same_target': sum(row['same_target'] for row in first),
        'selected_actor_overlap_rejections': sum(group['selected_actor_overlap_rejections'] for group in groups),
        'original_a_group_overlap_frames': sum(row['original_a_group_overlaps_b'] for row in frames),
        'both_selected_actions_differ_from_actual_BASE': all(
            row['a_action'] != row['base_action_a'] and row['b_action'] != row['base_action_b'] for row in frames),
    }


def analyze_source(label, set_name, relative_path):
    folder = ROOT / relative_path
    records = read(folder/'episodes.json')
    groups = {row['episode']:{'source':label, 'set':set_name, 'episode':row['episode'],
        'scenario_sha256':row['scenario_sha256'], 'initial_state_sha256':row['initial_state_sha256'],
        'decision_frames':0, 'eligible_a_frames':0, 'eligible_b_frames':0,
        'selected_actor_overlap_rejections':0, 'first_anchor':None, 'joint_frames':[]} for row in records}
    # Runtime transition events use incremented step indices; map back to
    # their corresponding pre-action decision before checking action changes.
    actual = {(event['episode'],event['step']-1):event['actions']
              for event in events(folder/'events.jsonl') if event['event']=='step'}
    last_observation = None
    last_key = None
    for event in events(folder/'events.jsonl'):
        if event['event']=='skill_observation':
            last_observation = event['payload']
            last_key = (event['episode'],event['step'])
        if event['event']!='skill_step':
            continue
        key = (event['episode'],event['step'])
        assert last_key == key, 'Observation/decision correspondence'
        group = groups[event['episode']]
        group['decision_frames'] += 1
        router = event['round3_router']
        assert router['window'] is None and router['selected_now']=='BASE', 'Only BASE logs are admitted'
        proposals = router['proposals']
        group['eligible_a_frames'] += 'cooldown_kite' in proposals
        group['eligible_b_frames'] += 'shot_commit' in proposals
        if not {'cooldown_kite','shot_commit'} <= set(proposals):
            continue
        a,b = proposals['cooldown_kite'],proposals['shot_commit']
        assert a['controlled_units'] and len(b['controlled_units'])==1
        actor_a = min(a['controlled_units'],key=lambda actor:int(actor[1:]))
        actor_b = b['controlled_units'][0]
        if actor_a == actor_b:
            group['selected_actor_overlap_rejections'] += 1
            continue
        state = last_observation['state']
        base_actions = actual[key]
        action_a,action_b = a['actions'][int(actor_a[1:])],b['actions'][int(actor_b[1:])]
        assert 2 <= action_a <= 5 and action_b >= 6
        for actor,action in ((actor_a,action_a),(actor_b,action_b)):
            assert str(action) in last_observation['questions'][actor]['criteria'], 'Illegal proposed action'
            assert action != base_actions[int(actor[1:])], 'Selected actor has no real action difference'
        target_a,target_b = a['facts']['moves'][actor_a]['target'],b['facts']['target']
        assert action_b == 6+int(target_b[1:])
        row = {'step':event['step'], 'game_loop':event['game_loop'],
            'a_actor':actor_a, 'b_actor':actor_b,
            'a_type':state['allies'][actor_a]['type'], 'b_type':state['allies'][actor_b]['type'],
            'original_a_actors':list(a['controlled_units']), 'original_b_actors':list(b['controlled_units']),
            'original_a_group_overlaps_b':bool(set(a['controlled_units']) & set(b['controlled_units'])),
            'a_target':target_a, 'b_target':target_b, 'same_target':target_a==target_b,
            'a_action':action_a, 'b_action':action_b,
            'base_action_a':base_actions[int(actor_a[1:])], 'base_action_b':base_actions[int(actor_b[1:])],
            'actual_BASE_actions':base_actions,
            'original_a_proposal_actions':a['actions'], 'original_b_proposal_actions':b['actions']}
        group['joint_frames'].append(row)
        if group['first_anchor'] is None:
            group['first_anchor'] = row
    result = list(groups.values())
    return {'source':label, 'set':set_name, 'path':relative_path,
            'input_sha256':{name:sha(folder/name) for name in ('run.json','summary.json','manifest.json','episodes.json','events.jsonl')},
            'summary':summary(result), 'groups':result}


def analyze():
    sources = [analyze_source(*source) for source in SOURCES]
    groups = [group for source in sources for group in source['groups']]
    assert len({group['scenario_sha256'] for group in groups}) == len(groups), 'Duplicate scene across sources'
    return {'version':1, 'status':'complete_read_only_coverage',
            'script_sha256':sha(__file__),
            'semantics':{
                'selection':'A=lowest numeric actor ID in current cooldown_kite proposal; B=fixed shot_commit actor; both eligible at the same BASE frame and A!=B',
                'step_index':'zero-based control decision index',
                'no_opportunity':'All source scenes retained; first_anchor=null and joint_frames=[] when no opportunity',
                'outcomes':'No terminal outcome used for event selection or included as benefit evidence',
                'unit':'Scenario coverage is distinct from repeated joint frames; frames are not independent samples',
                'variant':'Original A may control multiple units; selecting one A defines a new candidate variant requiring separate execution acceptance',
                'information':'Proposals use the current shared-observation controller, not a decentralized role protocol',
                'scope':'Opportunity and action-difference evidence only; no H2 intervention, synergy estimate or new simulation',
            },
            'summaries':{'primary':summary([g for g in groups if g['set']=='primary']),
                         'supplemental':summary([g for g in groups if g['set']=='supplemental']),
                         'all_unique':summary(groups)},
            'sources':sources}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'artifacts/research_sequence_v1_20261109/h2_coverage.json')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; use a new path to retain prior evidence')
    report = analyze()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write('\n')
    print(json.dumps(report['summaries'],ensure_ascii=False,indent=2))


if __name__=='__main__':main()
