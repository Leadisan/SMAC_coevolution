"""Independent new-scene coverage and fixed H2 replication accounting."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import copy
from skill_evolution import pilot as p
from skill_evolution.round2 import audit as core
from skill_evolution.timing_study import learning
from skill_evolution.collaboration_study import audit as ca
from skill_evolution.coverage_followup import runtime as r
from skill_evolution.coverage_followup.preflight import advance,PRESET
from skill_evolution.coverage_followup.study import verify,H1_ARMS,MODES


def h1_audit(study,split,protocol):
    audits={mode:learning.audit_runs(study/split/mode,H1_ARMS) for mode in MODES}
    details={};all_failures=[];budget={};source_hashes={}
    baseline_by_mode={}
    for mode in MODES:
        runs={arm:core.load_run(study/split/mode/arm) for arm in H1_ARMS}
        groups=audits[mode]['groups'];rows=[];steps_total=0
        for arm,run in runs.items():
            meta=run['run']['coverage_experiment']
            assert meta['anchor_mode']==mode and meta['arm']==arm and meta['split']==split
            assert meta['protocol_sha256']==p.sha(study/'protocol.json')
            assert meta['source_hashes']==protocol['source_hashes']
            assert run['manifest']['sha256']==protocol['splits'][split]['manifest_sha256']
            source_hashes[f'{mode}/{arm}']=audits[mode]['provenance'][arm]
            steps_total+=sum(ep['steps'] for ep in run['episodes'])
        baseline_by_mode[mode]=runs['skip']
        for g in groups:
            ep=g['episode'];traces={arm:learning.trace_episode(run,ep) for arm,run in runs.items()}
            base=traces['skip'];manager=r.Manager(anchor_mode=mode,arm='skip',**PRESET)
            for step,event in base['observations'].items():
                actions,telemetry=advance(manager,event['payload'])
                actual=base['timing'][step]
                assert actions==base['steps'][step]['actions'],'BASE replay'
                for key in ('anchor','anchor_now','memory_sha256','state_input_sha256'):
                    assert telemetry['h1_timing'][key]==actual[key],('anchor replay',mode,ep,step,key)
            arms={}
            for arm,trace in traces.items():
                changed=[s for s in trace['window_steps'] if trace['timing'][s]['selected_actions']!=trace['timing'][s]['baseline_actions']]
                for s in trace['steps']:
                    extra=trace['decisions'][s]['h1_coverage']
                    assert extra['anchor_mode']==mode and extra['executor_changed'] is False
                all_failures.extend({'mode':mode,'arm':arm,'episode':ep,**v} for v in trace['command_failures'])
                arms[arm]={'win':g['wins'][arm],'intent':trace['chosen_delay'],'started':bool(trace['window_steps']),
                    'slots':len(trace['window_steps']),'changed_steps':changed,'end':trace['end'],
                    'terminal_before_launch':bool(trace['anchor'] and trace['chosen_delay'] is not None and not trace['window_steps'] and not trace['end'])}
            delayed=sum(bool(arms[arm]['changed_steps']) for arm in ('d2','d4'))
            rows.append({'episode':ep,'scenario_sha256':g['scenario_sha256'],'anchor':g['anchor'],'arms':arms,
                         'delayed_modified_choices':delayed,'has_delayed_alternative':delayed>0,
                         'nonzero_win_label':any(g['wins'][a]!=g['wins']['skip'] for a in H1_ARMS[1:])})
        summary={'scenarios':len(rows),'anchors':sum(x['anchor'] is not None for x in rows),
            'delayed_modified_choices':sum(x['delayed_modified_choices'] for x in rows),
            'scenes_with_delayed_alternative':sum(x['has_delayed_alternative'] for x in rows),
            'nonzero_win_label_scenes':sum(x['nonzero_win_label'] for x in rows),
            'arms':{arm:{'wins':sum(x['arms'][arm]['win'] for x in rows),
                         'started_scenes':sum(x['arms'][arm]['started'] for x in rows),
                         'changed_scenes':sum(bool(x['arms'][arm]['changed_steps']) for x in rows),
                         'window_slots':sum(x['arms'][arm]['slots'] for x in rows),
                         'changed_steps':sum(len(x['arms'][arm]['changed_steps']) for x in rows)} for arm in H1_ARMS}}
        details[mode]={'summary':summary,'rows':rows,'frozen_timing_audit':audits[mode]}
        budget[mode]={'games':len(rows)*4,'environment_steps':steps_total}
    comparisons=[]
    for ep in range(1,len(details['legacy']['rows'])+1):
        left=learning.trace_episode(baseline_by_mode['legacy'],ep);right=learning.trace_episode(baseline_by_mode['alternative'],ep)
        assert left['start']==right['start'] and left['observations']==right['observations'] and left['steps']==right['steps'],'cross-mode BASE differs'
        assert [v['memory_sha256'] for v in left['timing'].values()]==[v['memory_sha256'] for v in right['timing'].values()]
        l,n=(details[mode]['rows'][ep-1] for mode in MODES)
        comparisons.append({'episode':ep,'scenario_sha256':l['scenario_sha256'],
                            'delayed_choice_difference':n['delayed_modified_choices']-l['delayed_modified_choices'],
                            'scene_coverage_difference':int(n['has_delayed_alternative'])-int(l['has_delayed_alternative'])})
    primary=ca.interval([x['delayed_choice_difference'] for x in comparisons])
    scene=ca.interval([x['scene_coverage_difference'] for x in comparisons])
    passed=bool(not all_failures and primary['mean']>0 and primary['bootstrap_95'] and primary['bootstrap_95'][0]>0)
    return {'version':1,'status':'complete','phase':'h1','split':split,'protocol_sha256':p.sha(study/'protocol.json'),
        'source_hashes_verified':True,'analysis_sha256':p.sha(__file__),'inputs_sha256':source_hashes,
        'games':sum(v['games'] for v in budget.values()),'budget':budget,'groups':details,'paired_coverage':comparisons,
        'summary':{'modes':{mode:details[mode]['summary'] for mode in MODES},'primary_choice_difference':primary,
                   'scene_coverage_difference':scene,'coverage_signal_supported':passed,'method_superiority_tested':False},
        'cross_mode_base_identical':True,'command_failures':all_failures,'command_acceptance_passed':not all_failures,
        'limits':['Coverage concerns the event AND actor/target-binding package, not an event-only ablation.',
                  'An unchanged executor body does not imply the old and new targeting semantics are identical.',
                  'Cooldown is a firing proxy, not hit attribution; delayed failures stay in denominators.',
                  'Exploratory interval over independent scenes; coverage gain is not win gain or timing-learner superiority.']}


def audit(study,split):
    study=Path(study).resolve();protocol,manifest=verify(study,split)
    status=p.read(study/(split+'_execution_status.json'))
    assert status['status']=='complete' and status['protocol_sha256']==p.sha(study/'protocol.json')
    if protocol['phase']=='h1':return h1_audit(study,split,protocol)
    result=ca.audit(study,split)
    result['summary']={'coverage':result['coverage'],'all_scenarios':result['all_scenarios'],
        'primary_lag':4,'primary_interaction':result['all_scenarios']['lags']['4']['interaction'],
        'independent_replication':True,'discovery_pooled':False}
    result['budget']={arm:{'games':len(core.read(study/split/arm/'episodes.json')),
                          'environment_steps':sum(e['steps'] for e in core.read(study/split/arm/'episodes.json'))} for arm in ca.ARMS}
    return result
