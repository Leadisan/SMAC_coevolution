"""Protect role scope, delay, unknown-terminal and scene-group effect semantics."""
import copy
import unittest

from skill_evolution.collaboration_study import audit


def fixture(arm='ab2'):
    """Synthetic trace for auditing only; not simulator evidence."""
    flags=audit.spec(arm);events=[];anchor=None;n=3
    record={'episode':1,'scenario_sha256':'scene','initial_state_sha256':'initial',
            'steps':4,'reward':0.,'outcome':'loss'}
    events.append({'event':'episode_started','episode':1,'game_loop':2,
                   'scenario_sha256':'scene','initial_state_sha256':'initial'})
    for step in range(4):
        loop=2+8*step
        payload={'state':{'game_loop':loop,'step_mul':8},
                 'questions':{f'u{i}':{'criteria':{str(a):{} for a in (1,2,3,6,7)}} for i in range(n)}}
        if anchor is None:
            anchor={'step':0,'game_loop':loop,'a_actors':['u0','u1'],
                    'a_targets':{'u0':'e0','u1':'e1'},'b_actor':'u2','b_target':'e0',
                    'state_input_sha256':audit.core.digest(payload),'memory_sha256':'memory0'}
        baseline=[1,1,1];result=list(baseline);windows={};ends={};phases={}
        for role in ('a','b'):
            enabled=flags['enabled_'+role]
            due=flags['b_delay'] if role=='b' and enabled else 0
            windows[role]=None;ends[role]=None
            if not enabled:phases[role]='skipped'
            elif step<due:phases[role]='waiting'
            elif step<due+2:
                phases[role]='running';before=list(result)
                controlled=['u0','u1'] if role=='a' else ['u2']
                for actor in controlled:result[int(actor[1:])]=2 if role=='a' else 6
                windows[role]={'role':role,'slot':step-due+1,'max_slots':4,
                    'controlled_units':controlled,'target':None if role=='a' else 'e0',
                    'baseline_actions':before,'original_baseline_actions':baseline,
                    'selected_actions':list(result),'changed_units':controlled,
                    'execution_facts':{'moves':{}}}
            else:
                phases[role]='completed'
                if step==due+2:ends[role]={'reason':'executor_completed','slots':2,'started':True}
        t={'version':1,'arm':arm,'step':step,**flags,'anchor_now':step==0,'anchor':copy.deepcopy(anchor),
           'a_window':windows['a'],'b_window':windows['b'],'a_end':ends['a'],'b_end':ends['b'],
           'a_phase':phases['a'],'b_phase':phases['b'],'baseline_actions':baseline,
           'selected_actions':result,'changed_units':[f'u{i}' for i,(a,b) in enumerate(zip(baseline,result)) if a!=b],
           'state_input_sha256':audit.core.digest(payload),'memory_sha256':'memory'+str(step),
           'repair_guard':{'blocked_until':{}}}
        events.append({'event':'skill_observation','episode':1,'step':step,'payload':payload})
        events.append({'event':'skill_step','episode':1,'step':step,'game_loop':loop,'h2_collaboration':t})
        events.append({'event':'step','episode':1,'step':step+1,'game_loop':loop,'actions':result,
                       'reward':0.,'terminated':step==3,'feedback':{'response_mapping':'exact',
                       'from_game_loop':loop,'to_game_loop':loop+8,
                       'actors':{f'u{i}':{'requested_action_id':str(action),'submission':'accepted','observation_errors':[]}
                                 for i,action in enumerate(result)}}})
    events.append({'event':'episode_completed',**record})
    return {'events':events,'episodes':[record],
            'manifest':{'env_args':{'capability_config':{'n_units':3},'step_mul':8}},
            'run':{'collaboration_experiment':{'arm':arm}}}


class CollaborationAuditTests(unittest.TestCase):
    def test_valid_full_A_group_and_delayed_B_windows(self):
        trace=audit.trace_episode(fixture('ab2'),1)
        self.assertEqual(trace['anchor']['a_actors'],['u0','u1'])
        self.assertEqual(trace['windows'],{'a':[0,1],'b':[2,3]})
        self.assertEqual(trace['first_actual_intervention'],0)
        self.assertFalse(trace['execution_failures'])

    def test_terminal_before_B_deadline_is_retained_without_fake_start(self):
        trace=audit.trace_episode(fixture('b4'),1)
        self.assertEqual(trace['windows']['b'],[])
        self.assertEqual(trace['ends']['b'],[])
        self.assertEqual(trace['traces'][3]['b_phase'],'waiting')
        self.assertIsNone(trace['first_actual_intervention'])
        self.assertEqual(trace['outcome'],'loss')

    def test_reject_overlap_or_rebound_actor_and_target(self):
        for field,value in [('controlled_units',['u1']),('target','e1')]:
            run=fixture('ab2')
            event=next(e for e in run['events'] if e['event']=='skill_step' and e['step']==2)
            event['h2_collaboration']['b_window'][field]=value
            with self.assertRaises(audit.core.AuditError):audit.trace_episode(run,1)

    def test_reject_B_action_before_due_even_when_merge_is_self_consistent(self):
        run=fixture('ab2')
        event=next(e for e in run['events'] if e['event']=='skill_step' and e['step']==1)
        t=event['h2_collaboration'];before=list(t['selected_actions']);after=[2,2,6]
        t['b_window']={'role':'b','slot':1,'max_slots':4,'controlled_units':['u2'],'target':'e0',
            'baseline_actions':before,'original_baseline_actions':[1,1,1],
            'selected_actions':after,'changed_units':['u2'],'execution_facts':{}}
        t['b_phase']='running';t['selected_actions']=after;t['changed_units']=['u0','u1','u2']
        transition=next(e for e in run['events'] if e['event']=='step' and e['step']==2)
        transition['actions']=after;transition['feedback']['actors']['u2']['requested_action_id']='6'
        with self.assertRaisesRegex(audit.core.AuditError,'deadline'):
            audit.trace_episode(run,1)

    def test_extra_role_prefix_checks_keep_waiting_semantics(self):
        a=audit.trace_episode(fixture('a'),1)
        ab=audit.trace_episode(fixture('ab2'),1)
        result=audit.match_actual_pair(a,ab,'a_vs_ab2',2)
        self.assertEqual(result['first_actual_difference'],2)
        corrupted=copy.deepcopy(ab);corrupted['observations'][1]['state']['game_loop']+=1
        with self.assertRaises(audit.core.AuditError):audit.match_actual_pair(a,corrupted,'a_vs_ab2',2)

    def test_interaction_uses_grouped_four_arm_difference_and_keeps_noop(self):
        first={arm:0 for arm in audit.ARMS};first.update(a=1,b0=1,ab0=1)
        second={arm:0 for arm in audit.ARMS};second.update(ab0=1)
        noop={arm:1 for arm in audit.ARMS}
        result=audit.statistics_for([{'wins':wins} for wins in (first,second,noop)])
        self.assertEqual(result['groups'],3)
        # Scene interactions -1,+1,0 average zero; averaging arm rows
        # independently would destroy this paired structure.
        self.assertEqual(result['lags']['0']['interaction']['mean'],0)
        self.assertEqual(result['lags']['0']['combo_vs']['skip']['mean'],2/3)
        self.assertIsNotNone(result['lags']['0']['interaction']['bootstrap_95'])
        self.assertIsNone(audit.statistics_for([])['lags']['0']['interaction']['mean'])
        self.assertIsNone(audit.interval([0,0,0])['bootstrap_95'])


if __name__=='__main__':unittest.main()
