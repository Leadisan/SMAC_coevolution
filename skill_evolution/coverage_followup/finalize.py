"""Post-run independent raw-count audit and multidimensional modification records.

No fitting, candidate selection, simulation or mutation of frozen inputs.
"""
from __future__ import annotations
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from skill_evolution import pilot as p
from skill_evolution.round2 import audit as core
from skill_evolution.coverage_followup.study import write

FILES=('run.json','summary.json','manifest.json','episodes.json','events.jsonl')
PLAN={'h1':{'smoke':('legacy','alternative'),'fresh':('legacy','alternative')},'h2':{'replication':(None,)}}
ARMS={'h1':('skip','now','d2','d4'),'h2':('skip','a','b0','b2','b4','ab0','ab2','ab4')}


def counts(run,phase):
    per_scene=[]
    for record in run['episodes']:
        ep=record['episode'];events=[e for e in run['events'] if e.get('episode')==ep]
        starts=[e for e in events if e['event']=='episode_started'];ends=[e for e in events if e['event']=='episode_completed']
        assert len(starts)==len(ends)==1
        assert all(ends[0].get(k)==v for k,v in record.items())
        steps=core.indexed(events,'step',-1);decisions=core.indexed(events,'skill_step');obs=core.indexed(events,'skill_observation')
        assert steps.keys()==decisions.keys()==obs.keys()
        assert len(steps)==record['steps'] and [i for i,e in steps.items() if e['terminated']]==[record['steps']-1]
        assert core.close(sum(e['reward'] for e in steps.values()),record['reward'])
        row={'episode':ep,'scenario_sha256':record['scenario_sha256'],'sc2_seed':run['manifest']['episodes'][ep-1]['sc2_seed'],
             'win':int(record['outcome']=='win'),'steps':record['steps'],
             'observable_trace_sha256':core.digest({'observations':obs,'steps':steps})}
        if phase=='h1':
            windows=[e['h1_timing'] for e in decisions.values() if e['h1_timing']['window'] is not None]
            row.update(started=bool(windows),slots=len(windows),changed_steps=sum(t['selected_actions']!=t['baseline_actions'] for t in windows))
            row['first_changed_step']=next((t['step'] for t in windows if t['selected_actions']!=t['baseline_actions']),None)
        else:
            timing=[e['h2_collaboration'] for e in decisions.values()]
            row['anchor']=timing[-1]['anchor']
            for role in ('a','b'):
                windows=[t[role+'_window'] for t in timing if t[role+'_window'] is not None]
                row[role+'_slots']=len(windows)
                row[role+'_changed_steps']=sum(bool(w['changed_units']) for w in windows)
        per_scene.append(row)
    return {'games':len(per_scene),'steps':sum(r['steps'] for r in per_scene),'wins':sum(r['win'] for r in per_scene),'rows':per_scene}


def finalize(root):
    root=Path(root).resolve();hashes={};cache={}
    def sha(path):
        path=Path(path).resolve()
        if path not in cache:cache[path]=p.sha(path)
        return cache[path]
    data={};fresh_groups=[];budget={};audits={};protocols={}
    for phase,splits in PLAN.items():
        study=root/phase;protocol=p.read(study/'protocol.json');protocols[phase]=protocol
        hashes[str(study/'protocol.json')]=sha(study/'protocol.json')
        for rel,value in protocol['source_hashes'].items():
            assert sha(ROOT/rel)==value,('source drift',rel)
            if rel.endswith('.py'):assert sha(study/'source_snapshot'/rel)==value
        for split,modes in splits.items():
            status=p.read(study/(split+'_execution_status.json'))
            assert status['status']=='complete' and status['protocol_sha256']==sha(study/'protocol.json')
            audited=p.read(study/(split+'_audit.json'));audits[(phase,split)]=audited
            assert audited['status']=='complete' and audited['command_acceptance_passed']
            assert audited['protocol_sha256']==sha(study/'protocol.json')
            assert audited['audit_revision']['adapter_sha256']==sha(ROOT/'skill_evolution/coverage_followup/audit_v2.py')
            hashes[str(study/(split+'_audit.json'))]=sha(study/(split+'_audit.json'))
            manifest=p.read(study/(split+'.json'));p.validate_manifest(manifest)
            assert manifest['sha256']==protocol['splits'][split]['manifest_sha256']
            fresh_groups.extend(manifest['episodes'])
            total={'games':0,'environment_steps':0,'replays':0}
            for mode in modes:
                for arm in ARMS[phase]:
                    runpath=study/split/mode/arm if mode else study/split/arm
                    run=core.load_run(runpath);raw=counts(run,phase)
                    assert run['manifest']['sha256']==manifest['sha256']
                    meta=run['run']['timing_experiment' if phase=='h1' else 'collaboration_experiment']
                    assert meta['source_hashes']==protocol['source_hashes'] and meta['protocol_sha256']==sha(study/'protocol.json')
                    expected=audited['inputs_sha256'][f'{mode}/{arm}'] if mode else {f:audited['input_sha256'][str(runpath/f)] for f in FILES}
                    for f in FILES:
                        assert sha(runpath/f)==expected[f]
                        hashes[str(runpath/f)]=sha(runpath/f)
                    for replay in (runpath/'replays').glob('*.SC2Replay'):hashes[str(replay)]=sha(replay)
                    if phase=='h1':
                        summary=audited['summary']['modes'][mode]['arms'][arm]
                        assert raw['wins']==summary['wins']
                        assert sum(r['started'] for r in raw['rows'])==summary['started_scenes']
                        assert sum(r['changed_steps']>0 for r in raw['rows'])==summary['changed_scenes']
                    else:
                        assert raw['wins']==audited['all_scenarios']['wins'][arm]
                        for row,group in zip(raw['rows'],audited['groups']):
                            for role in ('a','b'):assert row[role+'_slots']==group['arms'][arm][role+'_slots']
                    data[(phase,split,mode,arm)]=raw
                    total['games']+=raw['games'];total['environment_steps']+=raw['steps'];total['replays']+=raw['games']
            assert total['games']==status['games']==audited['games'];budget[f'{phase}/{split}']=total
    assert len(fresh_groups)==50
    for key in ('sha256','sc2_seed'):
        new={e[key] for e in fresh_groups};assert len(new)==50
        previous=set()
        for ref in protocols['h1']['historical_manifest_references']:
            path=ROOT/ref['path'];assert sha(path)==ref['sha256'];previous.update(e[key] for e in p.read(path)['episodes'])
        assert not new & previous
    for phase,protocol in protocols.items():
        assert sum(v['games'] for k,v in budget.items() if k.startswith(phase+'/'))==protocol['max_games']
    paired=[];distinct={mode:[] for mode in ('legacy','alternative')}
    for ep in range(16):
        counts_by_mode={}
        for mode in ('legacy','alternative'):
            counts_by_mode[mode]=sum(data[('h1','fresh',mode,a)]['rows'][ep]['changed_steps']>0 for a in ('d2','d4'))
            base_hash=data[('h1','fresh',mode,'skip')]['rows'][ep]['observable_trace_sha256']
            delayed=[data[('h1','fresh',mode,a)]['rows'][ep] for a in ('d2','d4')]
            different={x['observable_trace_sha256'] for x in delayed if x['observable_trace_sha256']!=base_hash}
            distinct[mode].append({'episode':ep+1,'distinct_delayed_nonbase_trajectories':len(different),
                'first_changed_steps':{a:data[('h1','fresh',mode,a)]['rows'][ep]['first_changed_step'] for a in ('now','d2','d4')}})
        paired.append(counts_by_mode['alternative']-counts_by_mode['legacy'])
    assert paired==[x['delayed_choice_difference'] for x in audits[('h1','fresh')]['paired_coverage']]
    interactions={str(l):[] for l in (0,2,4)}
    for ep in range(32):
        wins={arm:data[('h2','replication',None,arm)]['rows'][ep]['win'] for arm in ARMS['h2']}
        for lag in (0,2,4):
            value=wins[f'ab{lag}']-wins['a']-wins[f'b{lag}']+wins['skip'];interactions[str(lag)].append(value)
            assert value==audits[('h2','replication')]['groups'][ep]['interaction'][str(lag)]
    totals={k:sum(v[k] for v in budget.values()) for k in ('games','environment_steps','replays')};assert totals['games']==400
    report={'status':'complete','kind':'independent_raw_count_and_provenance_audit_not_efficacy_proof','script_sha256':sha(__file__),
        'totals':totals,'budget':budget,'new_independent_scenarios':50,'new_seeds_and_scenarios_disjoint':True,
        'source_and_snapshot_hashes_verified':True,'evidence_sha256':hashes,
        'independent_h1_paired_coverage_differences':paired,'independent_h2_interactions':interactions,
        'independent_h1_distinct_timing_trajectories':distinct,
        'h2_execution_coverage':{arm:{role:{'started_scenes':sum(r[role+'_slots']>0 for r in data[('h2','replication',None,arm)]['rows']),
             'changed_scenes':sum(r[role+'_changed_steps']>0 for r in data[('h2','replication',None,arm)]['rows']),
             'slots':sum(r[role+'_slots'] for r in data[('h2','replication',None,arm)]['rows'])} for role in ('a','b')} for arm in ARMS['h2']},
        'win_counts':{'/'.join(str(x) for x in key if x is not None):v['wins'] for key,v in data.items()},
        'default_policy_replaced':False,'trained_model':False}
    write(root/'final_audit.json',report)
    fresh=audits[('h1','fresh')];replication=audits[('h2','replication')]
    win_effects={}
    for arm in ('now','d2','d4'):
        candidate=data[('h1','fresh','alternative',arm)]['rows']
        win_effects[arm]={}
        for label,key in [('own_skip',('h1','fresh','alternative','skip')),
                          ('legacy_same_delay',('h1','fresh','legacy',arm))]:
            reference=data[key]['rows'];delta=[a['win']-b['win'] for a,b in zip(candidate,reference)]
            win_effects[arm][label]={'groups':len(delta),'gained':delta.count(1),'lost':delta.count(-1),
                                   'mean_win_difference':sum(delta)/len(delta),'per_scene':delta}
    case={'case_id':'alternative_target_event_0001','kind':'event_and_target_binding_patch',
        'proposal_source':'Assistant authored a new version after development-only action/observation inspection; no trained proposer or controlled model comparison.',
        'code':str((ROOT/'skill_evolution/coverage_followup/runtime.py').relative_to(ROOT)),
        'code_sha256':sha(ROOT/'skill_evolution/coverage_followup/runtime.py'),
        'original_executor_body':'skill_evolution/round3/executors.py',
        'executor_body_changed':False,'event_actor_target_binding_changed':True,
        'discovery':{'path':str(root/'preflight_alternative.json'),'sha256':sha(root/'preflight_alternative.json'),'used_holdout':False},
        'independent_validation':{'path':str(root/'h1/fresh_audit.json'),'sha256':sha(root/'h1/fresh_audit.json'),'scenarios':16,'games':128},
        'quality_dimensions':{'execution_contract_passed':fresh['command_acceptance_passed'],
            'delayed_coverage':fresh['summary']['primary_choice_difference'],
            'coverage_signal_supported':fresh['summary']['coverage_signal_supported'],
            'paired_terminal_effects_descriptive':win_effects,
            'distinct_delayed_trajectories':distinct,
            'nonzero_terminal_label_scenes':{m:v['nonzero_win_label_scenes'] for m,v in fresh['summary']['modes'].items()},
            'nonzero_terminal_label_cells':{m:sum(row['arms'][a]['win']!=row['arms']['skip']['win']
                 for row in block['rows'] for a in ('now','d2','d4')) for m,block in fresh['groups'].items()},
            'retrospective_oracle_headroom_wins':{m:sum(max(row['arms'][a]['win'] for a in ARMS['h1']) for row in block['rows'])
                 -max(sum(row['arms'][a]['win'] for row in block['rows']) for a in ARMS['h1']) for m,block in fresh['groups'].items()},
            'full_game_wins_by_mode_arm':{m:{a:v['arms'][a]['wins'] for a in ARMS['h1']} for m,v in fresh['summary']['modes'].items()}},
        'paired_scenes':fresh['paired_coverage'],
        'win_improving_preference_pair_eligible':False,
        'coverage_task_supervision_candidate':fresh['summary']['coverage_signal_supported'],
        'training_admission':'Requires dataset/task review; a coverage result is not policy win improvement. Original validation scenes must be retired from any later final test if used for training.',
        'LLM_learning_tested':False}
    write(root/'rsi_cases/alternative_target_event_0001.json',case)
    hypothesis={'case_id':'fixed_roles_lag4_replication_0001','kind':'hypothesis_replication_not_code_patch',
        'source':'artifacts/research_sequence_v1_20261109/h2/development_audit.json',
        'independent_result':{'path':str(root/'h2/replication_audit.json'),'sha256':sha(root/'h2/replication_audit.json')},
        'all_scenarios':replication['all_scenarios'],'coverage':replication['coverage'],
        'lag4_interaction_sign_counts':dict(Counter(interactions['4'])),
        'retrospective_oracle_diagnostic':{
            'oracle_wins':sum(max(g['wins'].values()) for g in replication['groups']),
            'best_fixed_observed_wins':max(replication['all_scenarios']['wins'].values()),
            'headroom_wins':sum(max(g['wins'].values()) for g in replication['groups'])-max(replication['all_scenarios']['wins'].values()),
            'scope':'Posthoc diagnostic using all eight outcomes, not a deployable or independently chosen policy.'},
        'trained_model':False,'modification_training_example':False,'promotion':False}
    write(root/'rsi_cases/fixed_roles_lag4_replication_0001.json',hypothesis)
    print(json.dumps({'status':report['status'],'totals':totals,
                      'coverage_signal_supported':case['quality_dimensions']['coverage_signal_supported'],
                      'nonzero_label_cells':case['quality_dimensions']['nonzero_terminal_label_cells'],
                      'h1_oracle_headroom':case['quality_dimensions']['retrospective_oracle_headroom_wins'],
                      'replication_primary':replication['summary']['primary_interaction']},ensure_ascii=False,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    finalize(parser.parse_args().root)
