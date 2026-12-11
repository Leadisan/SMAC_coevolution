"""Audit eight matched H2 arms and estimate scene-level interaction diagnostics."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from skill_evolution.round2 import audit as core

ARMS=('skip','a','b0','b2','b4','ab0','ab2','ab4')
LAGS=(0,2,4)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition,message):
    core.require(condition,'collaboration: '+message)


def spec(arm):
    require(arm in ARMS,'unknown arm')
    return {'enabled_a':arm=='a' or arm.startswith('ab'),
            'enabled_b':arm.startswith('b') or arm.startswith('ab'),
            'b_delay':int(arm[-1]) if arm not in ('skip','a') else None}


def trace_episode(run,ep):
    events=[event for event in run['events'] if event.get('episode')==ep]
    record=run['episodes'][ep-1]
    starts=[event for event in events if event['event']=='episode_started']
    ends=[event for event in events if event['event']=='episode_completed']
    require(len(starts)==len(ends)==1,'episode boundary count')
    require(all(ends[0].get(key)==value for key,value in record.items()),'end record mismatch')
    require(all(starts[0][key]==record[key] for key in ('scenario_sha256','initial_state_sha256')),'start identity')
    obs={step:event['payload'] for step,event in core.indexed(events,'skill_observation').items()}
    decisions=core.indexed(events,'skill_step');steps=core.indexed(events,'step',-1)
    require(obs.keys()==decisions.keys()==steps.keys(),'step coverage')
    require(len(steps)==record['steps']>0,'episode step count')
    require([step for step,event in steps.items() if event['terminated']]==[len(steps)-1],'terminal location')
    require(core.close(sum(event['reward'] for event in steps.values()),record['reward']),'reward sum')
    n=run['manifest']['env_args']['capability_config']['n_units']
    interval=run['manifest']['env_args']['step_mul']
    arm=run['run']['collaboration_experiment']['arm'];expected=spec(arm)
    anchor=None;anchor_count=0;windows={'a':[],'b':[]};end_rows={'a':[],'b':[]}
    traces={};failures=[];loop=starts[0]['game_loop'];actual_changes=[]
    for step,event in steps.items():
        state=obs[step]['state'];decision=decisions[step]
        t=decision.get('h2_collaboration');require(t is not None,'missing h2 telemetry')
        traces[step]=t
        require(t['version']==1 and t['arm']==arm and t['step']==step,'runtime identity')
        require(all(t[key]==value for key,value in expected.items()),'arm flags or delay mismatch')
        require(event['game_loop']==state['game_loop']==decision['game_loop']==loop,'clock mismatch')
        require(t['state_input_sha256']==core.digest(obs[step]),'input hash mismatch')
        require(t['selected_actions']==event['actions'],'selected/final action mismatch')
        core.legal_actions(t['baseline_actions'],obs[step],n);core.legal_actions(event['actions'],obs[step],n)
        feedback=event['feedback']
        require(feedback['response_mapping']=='exact','command response mapping')
        require(feedback['from_game_loop']==loop and feedback['to_game_loop']==loop+interval,'feedback clocks')
        for i,action in enumerate(event['actions']):
            require(feedback['actors'][f'u{i}']['requested_action_id']==str(action),'feedback/final action mismatch')
        loop+=interval
        if t['anchor_now']:
            require(anchor is None,'multiple anchors')
            anchor=t['anchor'];anchor_count+=1
            require(anchor['step']==step and anchor['game_loop']==state['game_loop'],'anchor clock')
            require(anchor['state_input_sha256']==t['state_input_sha256'],'anchor input hash')
            require(anchor['memory_sha256']==t['memory_sha256'],'anchor memory hash')
            actors=core.unit_indices(anchor['a_actors'],n)
            require(actors and anchor['b_actor'] not in anchor['a_actors'],'empty/overlapping anchor roles')
            require(set(anchor['a_targets'])==set(anchor['a_actors']),'initial A target diagnostic coverage')
        require(t['anchor']==anchor,'anchor mutation')
        combined=list(t['baseline_actions']);active=set()
        for role in ('a','b'):
            window=t[role+'_window'];end=t[role+'_end'];phase=t[role+'_phase']
            require(phase in ('seeking_anchor','skipped','waiting','running','completed','aborted'),'invalid role phase')
            enabled=expected['enabled_'+role]
            if anchor is None:
                require(window is None and end is None and phase=='seeking_anchor','role active without anchor')
            elif not enabled:
                require(window is None and end is None and phase=='skipped','disabled role acted')
            if window is not None:
                require(anchor is not None and enabled and not end_rows[role],'role window after end or without enabled anchor')
                due=anchor['step']+(expected['b_delay'] if role=='b' else 0)
                require(step==due+len(windows[role]),'role start deadline/contiguity')
                require(window['slot']==len(windows[role])+1<=4 and window['max_slots']==4,'role slot bound')
                expected_actors=anchor['a_actors'] if role=='a' else [anchor['b_actor']]
                require(window['role']==role and window['controlled_units']==expected_actors,'fixed actor membership')
                require(not active & set(expected_actors),'overlapping active action ownership')
                active.update(expected_actors)
                require(window['original_baseline_actions']==t['baseline_actions'],'original BASE differs')
                require(window['baseline_actions']==combined,'role merge input mismatch')
                core.legal_actions(window['selected_actions'],obs[step],n)
                changed=[f'u{i}' for i,(a,b) in enumerate(zip(combined,window['selected_actions'])) if a!=b]
                require(changed==window['changed_units'] and set(changed)<=set(expected_actors),'role changed uncontrolled unit')
                combined=list(window['selected_actions'])
                if role=='b':
                    require(window['target']==anchor['b_target'],'B target rebound')
                    require(combined[int(anchor['b_actor'][1:])]==6+int(anchor['b_target'][1:]),'B target/action mismatch')
                else:
                    for actor,move in window['execution_facts'].get('moves',{}).items():
                        original_action=t['baseline_actions'][int(actor[1:])]
                        require(original_action>=6 and move['target']=='e'+str(original_action-6),
                                'A target no longer follows current BASE assignment')
                        action=str(combined[int(actor[1:])])
                        require(action not in t['repair_guard']['blocked_until'].get(actor,{}),'A executed blocked movement')
                for actor in expected_actors:
                    response=feedback['actors'][actor]
                    if response['submission']!='accepted' or response.get('observation_errors'):
                        failures.append({'step':step,'role':role,'actor':actor,'feedback':response})
                windows[role].append(step)
                require(phase==('completed' if len(windows[role])==4 else 'running'),'window/phase mismatch')
            if end is not None:
                require(anchor is not None and enabled and not end_rows[role],'duplicate/unanchored role end')
                require(end['slots']==len(windows[role]) and end['started']==bool(windows[role]),'end slot/start mismatch')
                require(phase==('completed' if windows[role] else 'aborted'),'end phase mismatch')
                if windows[role]:
                    require(step in (windows[role][-1],windows[role][-1]+1),'end outside last-window boundary')
                    if step==windows[role][-1]:
                        require(len(windows[role])==4 and end['reason']=='collaboration_slot_cap','premature same-step end')
                else:
                    due=anchor['step']+(expected['b_delay'] if role=='b' else 0)
                    require(step==due,'abort missed fixed deadline')
                end_rows[role].append({'step':step,**end})
            if anchor is not None and enabled and window is None and end is None:
                due=anchor['step']+(expected['b_delay'] if role=='b' else 0)
                if not windows[role] and not end_rows[role]:
                    require(step<due and phase=='waiting','enabled role skipped launch deadline')
                elif end_rows[role]:
                    require(phase in ('completed','aborted'),'ended role resumed')
                else:
                    require(False,'unfinished role without window/end')
        require(combined==event['actions'],'combined roles/final action mismatch')
        changed=[f'u{i}' for i,(a,b) in enumerate(zip(t['baseline_actions'],combined)) if a!=b]
        require(changed==t['changed_units'] and set(changed)<=active,'combined changed scope')
        if changed:actual_changes.append(step)
    for role in ('a','b'):
        if windows[role] and not end_rows[role]:
            require(windows[role][-1]==len(steps)-1,'unterminated role before terminal')
    return {'observations':obs,'steps':steps,'decisions':decisions,'traces':traces,
            'start':starts[0],'anchor':anchor,'anchor_count':anchor_count,
            'windows':windows,'ends':end_rows,'execution_failures':failures,
            'first_actual_intervention':actual_changes[0] if actual_changes else None,
            'outcome':record['outcome']}


def recompute_skip_anchor(run,trace):
    """Rebuild original BASE and full original candidate groups on SKIP data."""
    from skill_evolution.round3 import runtime as original
    manager=original.BASE(max_steps=4,combat_params={'window_fire':True,'range_preserving_move':True,'target_scoring':True})
    expected=None
    for step,payload in trace['observations'].items():
        if not manager.active:manager.select('adaptive_focus_fire',posture='balanced')
        captured={}
        def capture(state,n,**kwargs):
            baseline=original.ALLOCATOR(state,n,**kwargs)
            a=original.executors.propose('cooldown_kite',state,baseline,kwargs)
            b=original.executors.propose('shot_commit',state,baseline,kwargs)
            captured.update(a=a,b=b)
            return baseline
        require(original.MODULE.allocate_adaptive_focus_fire is original.ALLOCATOR,'allocator already intercepted')
        original.MODULE.allocate_adaptive_focus_fire=capture
        try:actions,_=manager.step(payload,len(trace['steps'][step]['actions']))
        finally:original.MODULE.allocate_adaptive_focus_fire=original.ALLOCATOR
        manager.commit_final_actions(actions)
        require(actions==trace['steps'][step]['actions'],'SKIP not original BASE under replay')
        a,b=captured['a'],captured['b']
        if expected is None and a['eligible'] and b['eligible']:
            actor=b['plan']['controlled_units'][0]
            if actor not in a['plan']['controlled_units']:
                expected={'step':step,'a_actors':a['plan']['controlled_units'],
                          'a_targets':a['plan']['targets'],'b_actor':actor,'b_target':b['plan']['targets'][actor]}
    if expected is None:
        require(trace['anchor'] is None,'invented joint anchor')
    else:
        require(trace['anchor'] is not None and all(trace['anchor'][key]==value for key,value in expected.items()),
                'anchor differs from first disjoint full original A/B eligibility')
    return {'status':'passed','anchor':expected,'scope':'Original full kite actor group, not a single-actor variant; targets for A remain dynamically BASE-bound after anchor.'}


def match_prefix(reference,candidate,arm):
    require(reference['start']==candidate['start'],'paired start identity '+arm)
    require(reference['anchor']==candidate['anchor'],'common anchor mismatch '+arm)
    first=candidate['first_actual_intervention']
    if first is None:
        require(reference['observations']==candidate['observations'] and reference['steps']==candidate['steps'],
                'nonintervening branch not full identity '+arm)
        require(all(reference['traces'][step]['memory_sha256']==candidate['traces'][step]['memory_sha256']
                    for step in reference['steps']),'nonintervening policy-memory mismatch '+arm)
    else:
        for step in range(first+1):
            require(reference['observations'].get(step)==candidate['observations'][step],'observation prefix '+arm)
            require(reference['traces'][step]['memory_sha256']==candidate['traces'][step]['memory_sha256'],'policy memory prefix '+arm)
            if step<first:require(reference['steps'][step]==candidate['steps'][step],'action/feedback prefix '+arm)
    return {'status':'passed','first_actual_intervention':first,'whole_episode_identity':first is None}


def match_actual_pair(reference,candidate,label,minimum_difference_step):
    """Check A-only versus A+B until B actually changes an action."""
    require(reference['anchor']==candidate['anchor'],'role-ablation anchor mismatch '+label)
    limit=min(len(reference['steps']),len(candidate['steps']))
    changed=[step for step in range(limit)
             if reference['steps'][step]['actions']!=candidate['steps'][step]['actions']]
    first=changed[0] if changed else None
    if first is None:
        require(reference['observations']==candidate['observations'] and reference['steps']==candidate['steps'],
                'no additional role action but execution differs '+label)
        require(all(reference['traces'][step]['memory_sha256']==candidate['traces'][step]['memory_sha256']
                    for step in reference['steps']),'no-role-action policy-memory mismatch '+label)
    else:
        require(minimum_difference_step is not None and first>=minimum_difference_step,
                'additional role changed action before deadline '+label)
        for step in range(first+1):
            require(reference['observations'].get(step)==candidate['observations'][step],
                    'role-ablation observation prefix '+label)
            require(reference['traces'][step]['memory_sha256']==candidate['traces'][step]['memory_sha256'],
                    'role-ablation policy-memory prefix '+label)
            if step<first:require(reference['steps'][step]==candidate['steps'][step],
                                 'role-ablation action/feedback prefix '+label)
    return {'status':'passed','first_actual_difference':first,'whole_episode_identity':first is None}


def interval(values,seed=20261109):
    if not values:return {'groups':0,'mean':None,'bootstrap_95':None,'note':'No eligible scene groups.'}
    mean=statistics.mean(values)
    if len(set(values))<=1:
        return {'groups':len(values),'mean':mean,'bootstrap_95':None,
                'note':'Zero empirical variation; degenerate bootstrap omitted, not proof of zero population uncertainty.'}
    rng=random.Random(seed)
    samples=sorted(statistics.mean(rng.choices(values,k=len(values))) for _ in range(5000))
    return {'groups':len(values),'mean':mean,'bootstrap_95':[samples[125],samples[4874]],
            'note':'Exploratory scene-group bootstrap; all branches of each scene remain together.'}


def statistics_for(groups):
    result={'groups':len(groups),'wins':{arm:sum(g['wins'][arm] for g in groups) for arm in ARMS},'lags':{}}
    for lag in LAGS:
        b,ab='b'+str(lag),'ab'+str(lag)
        interaction=[g['wins'][ab]-g['wins']['a']-g['wins'][b]+g['wins']['skip'] for g in groups]
        result['lags'][str(lag)]={'interaction':interval(interaction),
            'combo_vs':{reference:interval([g['wins'][ab]-g['wins'][reference] for g in groups])
                        for reference in ('skip','a',b)}}
    return result


def audit(study,split):
    study=Path(study).resolve();protocol=core.read(study/'protocol.json')
    require(protocol['phase']=='h2' and protocol['arms']==list(ARMS),'phase/arms protocol mismatch')
    require(all(sha(ROOT/rel)==value for rel,value in protocol['source_hashes'].items()),'frozen source drift')
    completion=core.read(study/(split+'_execution_status.json'))
    require(completion['status']=='complete' and completion['protocol_sha256']==sha(study/'protocol.json'),'execution incomplete/stale')
    runs={arm:core.load_run(study/split/arm) for arm in ARMS}
    reference=runs['skip']
    for arm,run in runs.items():
        meta=run['run']['collaboration_experiment']
        require(meta['arm']==arm and meta['split']==split and meta['protocol_sha256']==sha(study/'protocol.json'),'run identity')
        require(meta['source_hashes']==protocol['source_hashes'],'run frozen-source metadata')
        require(run['manifest']==reference['manifest'],'arm manifest mismatch')
        require(run['manifest']['sha256']==protocol['splits'][split]['manifest_sha256'],'protocol manifest mismatch')
        for key in ('source_hashes','versions','env_args','skill_parameters'):
            require(run['run'][key]==reference['run'][key],'arm runtime metadata '+key)
    groups=[];failures=[]
    for ep in range(1,len(reference['episodes'])+1):
        traces={arm:trace_episode(run,ep) for arm,run in runs.items()}
        anchor_check=recompute_skip_anchor(reference,traces['skip'])
        prefixes={arm:match_prefix(traces['skip'],trace,arm) for arm,trace in traces.items()}
        joint_anchor=traces['skip']['anchor']
        ablation_prefixes={str(lag):match_actual_pair(traces['a'],traces['ab'+str(lag)],'a_vs_ab'+str(lag),
                                joint_anchor['step']+lag if joint_anchor else None) for lag in LAGS}
        group={'episode':ep,'scenario_sha256':reference['episodes'][ep-1]['scenario_sha256'],
               'anchor':joint_anchor,'anchor_recomputation':anchor_check,'prefixes':prefixes,
               'a_vs_ab_prefixes':ablation_prefixes,
               'wins':{arm:int(trace['outcome']=='win') for arm,trace in traces.items()},'arms':{}}
        for arm,trace in traces.items():
            failures.extend({'episode':ep,'arm':arm,**failure} for failure in trace['execution_failures'])
            group['arms'][arm]={'outcome':trace['outcome'],'a_slots':len(trace['windows']['a']),
                'b_slots':len(trace['windows']['b']),'a_end':trace['ends']['a'],'b_end':trace['ends']['b'],
                'final_a_phase':trace['traces'][len(trace['steps'])-1]['a_phase'],
                'final_b_phase':trace['traces'][len(trace['steps'])-1]['b_phase'],
                'first_actual_intervention':trace['first_actual_intervention']}
        group['interaction']={str(lag):group['wins']['ab'+str(lag)]-group['wins']['a']-group['wins']['b'+str(lag)]+group['wins']['skip'] for lag in LAGS}
        groups.append(group)
    anchored=[g for g in groups if g['anchor'] is not None]
    return {'version':1,'status':'complete','phase':'h2','split':split,'protocol_sha256':sha(study/'protocol.json'),
        'audit_script_sha256':sha(__file__),'source_hashes_verified':True,
        'input_sha256':{str(Path(run['path'])/name):sha(Path(run['path'])/name)
                         for run in runs.values() for name in ('run.json','summary.json','manifest.json','episodes.json','events.jsonl')},
        'games':sum(len(run['episodes']) for run in runs.values()),'groups':groups,
        'coverage':{'all_scenarios':len(groups),'common_anchor_scenarios':len(anchored),
                    'no_anchor_episodes':[g['episode'] for g in groups if g['anchor'] is None]},
        'integration_coverage': 'joint_anchor_observed' if anchored else 'unexercised_no_joint_anchor',
        'all_scenarios':statistics_for(groups),'anchor_conditional':statistics_for(anchored),
        'execution_failures':failures,'command_acceptance_passed':not failures,
        'promotion':False,'training_started':False,'default_policy_replaced':False,
        'claim':'Descriptive fixed-role relative-timing diagnostic; no best-lag selection, no learned/decentralized role claim, and no free-scheduler superiority claim.',
        'limits':['A full original group retained; A targets dynamically follow each branch BASE, while B actor/target stay bound.',
                  'No-anchor scenarios remain in the all-scenario denominator; conditional coverage is separate.',
                  'Interaction is additive on the win-probability scale; a positive point estimate alone is not validated collaboration benefit.',
                  'Observed-prefix matches do not establish hidden simulator-state cloning.',
                  'All prescribed lags reported; pilot intervals are exploratory and not multiplicity-adjusted.']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True);parser.add_argument('--split',choices=('smoke','development'),required=True)
    args=parser.parse_args();output=args.study/(args.split+'_audit.json')
    if output.exists():parser.error('Audit output exists; refusing overwrite')
    report=audit(args.study,args.split)
    with output.open('x') as stream:json.dump(report,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({key:report[key] for key in ('status','split','games','coverage','all_scenarios','anchor_conditional','command_acceptance_passed')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
