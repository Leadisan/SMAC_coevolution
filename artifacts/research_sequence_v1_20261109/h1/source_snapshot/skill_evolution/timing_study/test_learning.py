"""Protect grouped splits, success-only targets, randomization and trace claims."""
import copy
import random
import unittest
from unittest.mock import patch

from skill_evolution.timing_study import learning as l


def development():
    groups=[]
    for i in range(32):
        feature={'x':i%8}
        wins={'skip':int(i%8>=4),'now':int(i%8<4),'d2':int(i%8>=4),'d4':int(i%8>=4)}
        groups.append({'episode':i+1,'scenario_sha256':f'g{i}', 'features':feature,
                       'wins':wins,'delta':{a:wins[a]-wins['skip'] for a in l.BRANCHES[1:]}})
    return {'arms':list(l.BRANCHES),'split':'development','protocol_sha256':'protocol','groups':groups}


def minimal_run(arm='skip'):
    """Three fully logged steps with one optional two-slot attack invocation."""
    events=[]
    record={'episode':1,'scenario_sha256':'scene','initial_state_sha256':'initial','steps':3,'reward':0.,'outcome':'loss'}
    events.append({'event':'episode_started','episode':1,'scenario_sha256':'scene','initial_state_sha256':'initial','game_loop':0})
    anchor=None
    for step in range(3):
        payload={'state':{'game_loop':step*8,'step_mul':8,
                 'allies':{'u0':{'health':50.,'shield':0.,'max_health':100.,'max_shield':0.,'weapon_cooldown_loops':16.}},
                 'visible_enemies':{'e0':{'health':50.,'shield':0.,'max_health':100.,'max_shield':0.}},
                 'relations':{'u0':{'e0':{'smac_attack_available':True,'distance':3.}}}},
                 'questions':{'u0':{'criteria':{'1':{},'6':{}}}}}
        state_hash=l.core.digest(payload)
        if step==1:
            from skill_evolution.timing_study.runtime import local_features
            features=local_features(payload,'u0','e0')
            anchor={'step':1,'game_loop':8,'actor':'u0','target':'e0','features':features,
                    'local_feature_sha256':l.core.digest(features),'memory_sha256':'memory1','state_input_sha256':state_hash}
        chosen=0 if arm=='now' and anchor is not None else None
        action=6 if chosen==0 else 1
        window=None
        if action==6:
            window={'slot':step,'max_slots':4,'controlled_units':['u0'],'target':'e0',
                    'baseline_actions':[1],'selected_actions':[6],'changed_units':['u0']}
        end={'slots':2,'started':True,'reason':'observed_cooldown_restart'} if arm=='now' and step==2 else None
        t={'step':step,'anchor_now':step==1,'anchor':copy.deepcopy(anchor),'chosen_delay':chosen,
           'state_input_sha256':state_hash,'memory_sha256':f'memory{step}',
           'baseline_actions':[1],'selected_actions':[action],'window':window,'end':end}
        events.extend([
            {'event':'skill_observation','episode':1,'step':step,'payload':payload},
            {'event':'skill_step','episode':1,'step':step,'game_loop':step*8,'h1_timing':t},
            {'event':'step','episode':1,'step':step+1,'game_loop':step*8,'actions':[action],
             'reward':0.,'terminated':step==2,'feedback':{'response_mapping':'exact','from_game_loop':step*8,'to_game_loop':step*8+8,
             'actors':{'u0':{'requested_action_id':str(action),'submission':'accepted','observation_errors':[]}}}},
        ])
    events.append({'event':'episode_completed',**record})
    meta={'arm':arm,'protocol_sha256':'protocol','split':'smoke','source_hashes':{},'model_sha256':None}
    return {'episodes':[record],'events':events,'manifest':{'env_args':{'capability_config':{'n_units':1},'step_mul':8}},
            'run':{'manifest_sha256':'m','source_hashes':{},'versions':{},'env_args':{},'skill_parameters':{},'timing_experiment':meta}}


class LearningTests(unittest.TestCase):
    def test_conditional_gain_beats_fixed_in_known_synthetic_problem(self):
        model=l.fit_from_audit(development())
        self.assertEqual(model['best_fixed']['arm'],'skip')
        self.assertEqual(l.choose(model,'paired_tree',{'x':0}),0)
        self.assertIsNone(l.choose(model,'paired_tree',{'x':7}))
        self.assertEqual(len(model['training_groups']),24)
        self.assertEqual(len(model['validation_groups']),8)
        self.assertFalse(set(model['training_groups']) & set(model['validation_groups']))

    def test_validation_outcomes_do_not_change_fitted_tree(self):
        data=development(); original=l.fit_from_audit(data)
        for group in data['groups'][24:]:
            group['wins']={'skip':1,'now':0,'d2':0,'d4':0}
            group['delta']={'now':-1,'d2':-1,'d4':-1}
        changed=l.fit_from_audit(data)
        self.assertEqual(original['paired_tree']['tree'],changed['paired_tree']['tree'])
        self.assertEqual(original['imitation']['tree'],changed['imitation']['tree'])

    def test_imitation_ignores_paired_gain_labels(self):
        data=development(); original=l.fit_from_audit(data)
        for group in data['groups'][:24]:group['delta']={'now':-1,'d2':1,'d4':0}
        changed=l.fit_from_audit(data)
        self.assertEqual(original['imitation']['tree'],changed['imitation']['tree'])
        self.assertNotEqual(original['paired_tree']['tree'],changed['paired_tree']['tree'])

    def test_all_zero_gains_default_to_skip(self):
        data=development()
        for group in data['groups']:
            group['wins']={a:1 for a in l.BRANCHES};group['delta']={a:0 for a in l.BRANCHES[1:]}
        model=l.fit_from_audit(data)
        self.assertEqual(model['best_fixed']['arm'],'skip')
        self.assertIsNone(l.choose(model,'paired_tree',{'x':3}))
        self.assertIsNone(l.choose(model,'imitation',{'x':3}))
        self.assertEqual(model['random']['probabilities'],[1.,0.,0.,0.])

    def test_random_draws_independent_of_features_and_reproducible(self):
        model=l.fit_from_audit(development()); r1=random.Random(285001);r2=random.Random(285001)
        a=[l.choose(model,'random',{'x':0},r1) for _ in range(30)]
        b=[l.choose(model,'random',{'x':99},r2) for _ in range(30)]
        self.assertEqual(a,b)
        self.assertEqual(set(a),{None,0})
        with self.assertRaises(ValueError):l.choose(model,'random',{'x':0})

    def test_refuse_non_development_fit_and_duplicate_groups(self):
        data=development();data['split']='holdout'
        with self.assertRaises(l.core.AuditError):l.fit_from_audit(data)
        data=development();data['groups'][-1]['scenario_sha256']='g0'
        with self.assertRaises(l.core.AuditError):l.fit_from_audit(data)

    def test_empty_training_anchors_remain_skip_with_validation_schema(self):
        data=development()
        for group in data['groups'][:24]:
            group['features']=None
            group['wins']={a:0 for a in l.BRANCHES};group['delta']={a:0 for a in l.BRANCHES[1:]}
        model=l.fit_from_audit(data)
        self.assertEqual(model['feature_names'],['x'])
        self.assertEqual(model['training_anchored_groups'],0)
        self.assertEqual(model['fit_status'],'insufficient_training_anchor_support')
        self.assertIsNone(l.choose(model,'paired_tree',{'x':0}))
        self.assertIsNone(l.choose(model,'imitation',{'x':0}))

    def test_trace_rejects_actor_target_drift_and_noncontiguous_slots(self):
        run=minimal_run('now');self.assertEqual(l.trace_episode(run,1)['window_steps'],[1,2])
        for field,value in [('target','e1'),('slot',3)]:
            changed=copy.deepcopy(run)
            decisions=[e for e in changed['events'] if e['event']=='skill_step']
            decisions[-1]['h1_timing']['window'][field]=value
            with self.assertRaises(l.core.AuditError):l.trace_episode(changed,1)

    def test_common_prefix_audit_detects_observation_tampering(self):
        base,other=minimal_run(),minimal_run('now')
        def loaded(path):return base if path.name=='skip' else other
        with patch.object(l.core,'load_run',side_effect=loaded),patch.object(l,'sha',return_value='source'):
            result=l.audit_runs('/unused',('skip','now'))
            self.assertEqual(len(result['groups']),1)
        obs=next(e for e in other['events'] if e['event']=='skill_observation')
        obs['payload']['extra']='different'
        dec=next(e for e in other['events'] if e['event']=='skill_step')
        dec['h1_timing']['state_input_sha256']=l.core.digest(obs['payload'])
        with patch.object(l.core,'load_run',side_effect=loaded),patch.object(l,'sha',return_value='source'):
            with self.assertRaises(l.core.AuditError):l.audit_runs('/unused',('skip','now'))

    def test_no_launch_waiting_suffix_must_remain_identical(self):
        base,other=minimal_run(),minimal_run()
        other['run']['timing_experiment']['arm']='d4'
        for event in other['events']:
            if event['event']=='skill_step' and event['step']>=1:
                event['h1_timing']['chosen_delay']=4
        def loaded(path):return base if path.name=='skip' else other
        with patch.object(l.core,'load_run',side_effect=loaded),patch.object(l,'sha',return_value='source'):
            l.audit_runs('/unused',('skip','d4'))
        # Same anchor, but later BASE memory drift during the delay must fail.
        decisions=[e for e in other['events'] if e['event']=='skill_step']
        decisions[-1]['h1_timing']['memory_sha256']='altered_during_wait'
        with patch.object(l.core,'load_run',side_effect=loaded),patch.object(l,'sha',return_value='source'):
            with self.assertRaises(l.core.AuditError):l.audit_runs('/unused',('skip','d4'))

    def test_feature_hash_alone_cannot_authorize_hidden_input(self):
        run=minimal_run()
        for event in run['events']:
            if event['event']=='skill_step' and event['h1_timing']['anchor']:
                anchor=event['h1_timing']['anchor']
                anchor['features']['hidden_enemy_hp']=123.
                anchor['local_feature_sha256']=l.core.digest(anchor['features'])
        with self.assertRaises(l.core.AuditError):l.trace_episode(run,1)


if __name__=='__main__':unittest.main()
