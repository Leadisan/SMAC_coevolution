"""Build a development-only RSI retrieval index, not a patch-training dataset.

Reads the frozen H1 model's embedded development audit and its referenced
development files. It never opens H1 holdout data. Validation cases remain
separately tagged and excluded from the training-case retrieval list.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
ARMS=('skip','now','d2','d4')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=True,separators=(',',':')).encode()).hexdigest()


def relative(path):
    path=Path(path).resolve()
    try:return str(path.relative_to(ROOT))
    except ValueError:return str(path)


def event_index(path):
    episodes={}
    with Path(path).open() as stream:
        for line_number,line in enumerate(stream,1):
            event=json.loads(line)
            ep=event.get('episode')
            if ep is None:continue
            row=episodes.setdefault(ep,{'first_line':line_number,'last_line':line_number,
                'anchor_observation_line':None,'anchor_decision_line':None,
                'window_slots':0,'actual_changed_steps':0,'actual_changed_unit_steps':0,
                'anchor':None,'chosen_delay':None,'episode_completed_line':None})
            row['last_line']=line_number
            if event['event']=='skill_observation':
                row['latest_observation_step']=event['step']
                row['latest_observation_line']=line_number
            elif event['event']=='skill_step':
                timing=event['h1_timing']
                if timing['anchor_now']:
                    assert row['anchor'] is None,'duplicate anchor'
                    assert row['latest_observation_step']==event['step']
                    row.update(anchor=timing['anchor'],chosen_delay=timing['chosen_delay'],
                               anchor_observation_line=row['latest_observation_line'],
                               anchor_decision_line=line_number)
                if timing['window'] is not None:
                    row['window_slots']+=1
                    changed=sum(a!=b for a,b in zip(timing['baseline_actions'],timing['selected_actions']))
                    row['actual_changed_steps']+=int(changed>0)
                    row['actual_changed_unit_steps']+=changed
            elif event['event']=='episode_completed':
                row['episode_completed_line']=line_number
    return episodes


def label(delta,anchored):
    if not anchored:return 'no_anchor'
    return 'beneficial' if delta>0 else 'harmful' if delta<0 else 'neutral'


def build(model_path):
    model_path=Path(model_path).resolve();model=read(model_path)
    development=model['development_audit']
    assert development['status']=='complete' and development['split']=='development'
    assert development['arms']==list(ARMS)
    study=model_path.parent
    protocol_path=study/'protocol.json';protocol=read(protocol_path)
    assert sha(protocol_path)==model['protocol_sha256']==development['protocol_sha256']
    run_root=Path(development['runs']).resolve()
    assert run_root==study/'development','Refuse any non-development run path'
    groups=development['groups']
    assert len(groups)==32 and [g['episode'] for g in groups]==list(range(1,33))
    training=set(model['training_groups']);validation=set(model['validation_groups'])
    assert len(training)==24 and len(validation)==8 and not training&validation
    assert training|validation==set(model['development_groups'])=={g['scenario_sha256'] for g in groups}
    manifests={};raw_indices={};provenance={}
    for arm in ARMS:
        folder=run_root/arm;expected=development['provenance'][arm]
        assert set(expected)=={'run.json','summary.json','manifest.json','episodes.json','events.jsonl'}
        provenance[arm]={}
        for name,expected_hash in expected.items():
            path=folder/name;actual_hash=sha(path)
            assert actual_hash==expected_hash, 'Development source hash mismatch: '+str(path)
            provenance[arm][name]={'path':relative(path),'sha256':actual_hash}
        meta=read(folder/'run.json')['timing_experiment']
        assert meta['split']=='development' and meta['arm']==arm and meta['protocol_sha256']==model['protocol_sha256']
        manifests[arm]=read(folder/'manifest.json')
        assert manifests[arm]['sha256']==digest({k:v for k,v in manifests[arm].items() if k!='sha256'})
        raw_indices[arm]=event_index(folder/'events.jsonl')
    assert all(m==manifests['skip'] for m in manifests.values())
    manifest=manifests['skip'];assert len(manifest['episodes'])==32
    cases=[]
    for group in groups:
        ep=group['episode'];sid=group['scenario_sha256'];partition='train' if sid in training else 'validation'
        assert (ep<=24)==(partition=='train'),'Original split changed'
        scenario=manifest['episodes'][ep-1]
        assert scenario['sha256']==sid and scenario['index']==ep-1
        assert digest(scenario['episode_config'])==sid
        anchored=group['anchor'] is not None
        if anchored:
            assert group['features']==group['anchor']['features']
            assert digest(group['features'])==group['anchor']['local_feature_sha256']
        else:assert group['features'] is None
        deltas={arm:group['wins'][arm]-group['wins']['skip'] for arm in ARMS[1:]}
        assert deltas==group['delta']
        assert not (any(v>0 for v in deltas.values()) and any(v<0 for v in deltas.values())), 'Binary same-BASE effects cannot have both signs'
        scene_label=('no_anchor' if not anchored else 'beneficial' if any(v>0 for v in deltas.values())
                     else 'harmful' if any(v<0 for v in deltas.values()) else 'neutral')
        branches={}
        for arm in ARMS:
            source=group['arms'][arm];index=raw_indices[arm][ep]
            assert index['episode_completed_line'] is not None
            assert index['anchor']==group['anchor'] and index['chosen_delay']==source['chosen_delay']
            assert index['window_slots']==source['window_slots']
            assert group['wins'][arm]==int(source['outcome']=='win')
            slots=source['window_slots'];end=source['end']
            if not anchored:launch='no_anchor'
            elif arm=='skip':launch='skip_intent'
            elif slots>0:launch='started'
            elif end is not None:launch='aborted_before_start'
            else:launch='episode_ended_before_start'
            branches[arm]={'paired_label': 'reference' if arm=='skip' else label(deltas[arm],anchored),
                'delta_win_vs_skip':0 if arm=='skip' else deltas[arm],
                'outcome':source['outcome'],'won':group['wins'][arm],
                'intent_delay':source['chosen_delay'],'launch_status':launch,
                'actual_call_started':slots>0,'window_slots':slots,
                'actual_changed_steps':index['actual_changed_steps'],
                'actual_changed_unit_steps':index['actual_changed_unit_steps'],
                'episode_steps':source['steps'],'online_end':copy.deepcopy(end),
                'command_failures':copy.deepcopy(source['command_failures']),
                'trace':{'events':provenance[arm]['events.jsonl'],'manifest':provenance[arm]['manifest.json'],
                         'episode_event_lines':[index['first_line'],index['last_line']],
                         'anchor_observation_line':index['anchor_observation_line'],
                         'anchor_decision_line':index['anchor_decision_line'],
                         'episode_completed_line':index['episode_completed_line']}}
        cases.append({'case_id':f'h1-development-ep{ep:04d}-{sid[:12]}',
            'episode':ep,'scenario_sha256':sid,'initial_state_sha256':group['initial_state_sha256'],
            'sc2_seed':scenario['sc2_seed'],'partition':partition,'paired_scene_label':scene_label,
            'eligible_for_training_case_retrieval':partition=='train',
            'training_target_available':False,'validated_code_patch':None,'preference_pair':None,
            'anchor':copy.deepcopy(group['anchor']),'features':copy.deepcopy(group['features']),
            'branches':branches,'evidence_scope':development['evidence']})
    partitions={name:[case['case_id'] for case in cases if case['partition']==name] for name in ('train','validation')}
    summary={'scenarios':len(cases),'branches':len(cases)*len(ARMS),
        'partition_counts':dict(Counter(case['partition'] for case in cases)),
        'scene_label_counts':dict(Counter(case['paired_scene_label'] for case in cases)),
        'scene_labels_by_partition':{part:dict(Counter(case['paired_scene_label'] for case in cases if case['partition']==part)) for part in partitions},
        'branch_labels':dict(Counter(branch['paired_label'] for case in cases for arm,branch in case['branches'].items() if arm!='skip')),
        'actual_started_calls':{arm:sum(case['branches'][arm]['actual_call_started'] for case in cases) for arm in ARMS},
        'validated_patch_training_examples':0,'preference_pairs':0}
    return {'version':1,'status':'complete','kind':'development_case_retrieval_index_not_patch_training_data',
        'builder_sha256':sha(__file__),'source_model':{'path':relative(model_path),'sha256':sha(model_path)},
        'source_protocol':{'path':relative(protocol_path),'sha256':sha(protocol_path)},
        'source_provenance':provenance,'manifest_content_sha256':manifest['sha256'],
        'split_policy':{'train_case_ids':partitions['train'],'validation_case_ids':partitions['validation'],
                        'validation_allowed_for_training_or_training_retrieval':False,
                        'holdout_read':False,'grouping':'All four branches of one original scenario remain in one partition.'},
        'semantics':{'use':'Supports evidence retrieval and proposal diagnosis; no upper-model training is run.',
            'labels':'Observed paired terminal differences for fixed timing branches, not validated code-modification quality.',
            'beneficial_or_harmful':'Scene label means at least one timing has that observed sign against SKIP; it is not a universally good/bad Skill label.',
            'neutral':'No observed terminal flip, not proof of zero population effect.',
            'scope':'Actor-local trigger features over shared-observation BASE/executor and an existing heuristic anchor.',
            'outcomes':'Delay aborts, no-anchor cases and zero effects retained; proxy endings are not hit confirmation.',
            'training_gap':'Needs independently evaluated code patches and matched-budget proposal comparisons before constructing modification-quality supervision or preference pairs.'},
        'summary':summary,'cases':cases}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():parser.error('Output exists; refusing overwrite')
    index=build(args.model)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as stream:json.dump(index,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(index['summary'],ensure_ascii=False,indent=2))


if __name__=='__main__':main()
