"""CPU synthetic evidence pipeline; no SC2, GPU or upper API calls."""
from copy import deepcopy
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from .paths import HERE,ROOT,configure_runtime
configure_runtime()
from .zerg_option_shell import p0_schedule,validate_schedule,schedule_hash
from .option_analysis import (load_evaluations,align_arms,canonical_hash,paired_summary,
                              observation_metrics,file_hash,public_frame_hash,public_entry_from_arrays)
from .capability_card import build_capability_card,main as card_main
from .closed_loop_eval import evaluate_cross,main as cross_main
from .upper_prompt_contract import build_upper_prompt,parse_upper_response,main as prompt_main
from .test_exploration_v4 import episode

METRICS={}


def p1_schedule(offset=0):
    obj=p0_schedule();obj.update(name='P1_'+str(offset),mode='conditional',scope='all_live')
    obj['entry']['min_bane_dist_le']=3.0+offset*.1
    return validate_schedule(obj)


class EvidenceFixture:
    def __init__(self,folder):
        self.folder=Path(folder);self.expert_hash=canonical_hash('synthetic expert')
        files={'rl_v4/synthetic_fixture.py':canonical_hash('fixture source')}
        self.source_hash=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
        self.source=self.folder/'source_fingerprint.json'
        self.source.write_text(json.dumps(dict(files=files,source_sha256=self.source_hash,expert_sha256=self.expert_hash)))

    def arm(self,name,wins,library='K0',schedule=None,training_seed=101):
        folder=self.folder/name;folder.mkdir()
        for i,won in enumerate(wins):
            path=folder/f'{i:03d}';path.mkdir()
            a=episode('zerg',steps=8)
            # All arms share exactly the same public prefix and legal state.
            a['allies'][...,3:5]=np.array([[.30,.30],[.31,.30],[.32,.30],[.30,.31],[.31,.31]])
            a['summary']=np.zeros((8,5,25),np.float32)
            a['prev_exec_action']=np.ones((8,5),np.int64)
            a['summary'][3,:2,1]=[-.2,-.3]
            a['summary'][3,1,6]=1.
            a['actions'][2,0]=7  # enemy slot 1 is Baneling
            a['option_active']=np.zeros(8,bool);a['option_active'][1:4]=True
            a['option_window_id']=np.full(8,-1,np.int64);a['option_window_id'][1:4]=0
            a['option_step']=np.full(8,-1,np.int64);a['option_step'][1:4]=np.arange(3)
            a['terminated']=np.zeros(8,bool);a['terminated'][-1]=True
            a['truncated']=np.zeros(8,bool)
            a['latent_z'][:]=-1
            no_bane=i%4==3
            cell='compact|no_baneling' if no_bane else 'compact|has_baneling'
            events=[]
            if no_bane:
                a['option_active'][:]=False;a['option_window_id'][:]=-1;a['option_step'][:]=-1
                a['allies'][:,2,:3]=[1.,0.,0.]
                for j in (1,4):a['enemies'][:,j,:3]=[1.,0.,0.]
            else:
                events=[dict(window_id=0,entry_step=1,end_step=4,reason='bane_eliminated',
                    elimination_confirmed=False,visibility_lost=True,
                    entry_features=dict(opening_cell=cell,entry_bane_dist=2.9,
                        visible_bane_count=1,ready_hydras_at_entry=1,ally_clump_at_entry=2.,bane_killable_soon=False),
                    entry_public_sha256=canonical_hash('common entry'),
                    entry_prefix_sha256=hashlib.sha256(a['actions'][:1].astype('<i8').tobytes()).hexdigest(),
                    handover_attackable_ratio=.8)]
            from rl_v3.features import geometry_features
            a.update(geometry_features(a,'zerg'))
            if events:
                events[0]['entry_public_sha256']=public_frame_hash(a,1)
                events[0]['entry_features']=public_entry_from_arrays(a,1,cell)
            sched=validate_schedule(schedule or p0_schedule())
            meta=dict(schema='rl-v4-option-episode-v1',race='zerg',mode='option_window',purpose='evaluation',
                collection_mode='option_eval',sampling='greedy',library=library,
                library_sha256=canonical_hash([library,training_seed]),model_sha256=canonical_hash([library,training_seed,'model']),
                schedule_obj=sched,schedule_sha256=schedule_hash(sched),expert_sha256=self.expert_hash,
                source_sha256=self.source_hash,source_fingerprint=str(self.source),manifest_sha256=canonical_hash('panel'),
                scenario_sha256=canonical_hash(['scenario',i]),initial_state_sha256=canonical_hash(['initial',i]),
                sc2_seed=88000000+i,training_seed=training_seed,sample_seed=7,opening_cell=cell,
                num_latents=0,initial_latent_z=-1,
                episode_steps=8,window_events=events,outcome='win' if won else 'loss',
                actions_sha256=hashlib.sha256(a['actions'].astype('<i8').tobytes()).hexdigest(),
                manifest_source=dict(manifest_path=str(self.folder/'development.json')))
            np.savez_compressed(path/'episode.npz',**a,metadata_json=np.asarray(json.dumps(meta)))
            (path/'result.json').write_text(json.dumps(meta))
        return folder


class G9ReportsTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(dir=HERE/'runs',prefix='g9_reports_')
        self.addCleanup(temp.cleanup);self.folder=Path(temp.name);self.fx=EvidenceFixture(self.folder)

    def paired(self):
        p0=self.fx.arm('old',[1,0,1,1,0,0])
        p1=self.fx.arm('new',[1,1,0,1,1,0],library='K1')
        return load_evaluations(p0),load_evaluations(p1)

    def cross(self,two_seeds=False):
        results={}; values=dict(K0P0=[1,0,0,1],K1P0=[1,1,0,1],K0P1=[1,0,0,1],K1P1=[1,1,1,1])
        for name in values:
            paths=[]
            for s in ([101,202] if two_seeds else [101]):
                paths.append(self.fx.arm(f'{name}_{s}',values[name],name[:2],
                                        p0_schedule() if name.endswith('P0') else p1_schedule(),s))
            results[name]=load_evaluations(paths)
        return results

    def test_paired_statistics_exact_p_and_distinct_intervals(self):
        row=paired_summary([0]*16,[1]*16,repeats=200)
        self.assertEqual((row['rescued'],row['lost'],row['net']),(16,0,16))
        self.assertAlmostEqual(row['mcnemar_exact_p'],2./2**16)
        self.assertEqual(row['paired_difference_bootstrap95'],[1.,1.])
        self.assertGreater(row['candidate_wilson95'][0],.8)
        self.assertIsNone(paired_summary([],[],repeats=100)['baseline_wilson95'])

    def test_capability_six_deliverables_counterexample_unknown_and_disappearance(self):
        a,b=self.paired();card=build_capability_card(a,b,bootstrap_samples=150)
        for key in ('interface','trigger_statistics','applicability','tactical_effects',
                    'handover_and_failure','counterexamples','unknown_regions'):
            self.assertIn(key,card)
        self.assertEqual(card['overall']['net'],1)
        self.assertEqual(card['regression_games_total'],1)
        self.assertEqual(card['counterexamples'][0]['sc2_seed'],88000002)
        self.assertTrue(card['unknown_regions'])
        self.assertTrue(card['no_baneling_noninterference']['passed'])
        self.assertEqual(card['tactical_effects']['K1']['confirmed_bane_eliminations'],0)
        self.assertEqual(card['tactical_effects']['K1']['unconfirmed_bane_disappearances'],5)
        self.assertEqual(card['tactical_effects']['K1']['multi_hit_game_rate'],1.)
        self.assertGreater(card['tactical_effects']['K1']['action_counts']['attack_bane'],0)
        METRICS['card_fields']=7

    def test_first_entry_must_be_common_and_formal_cannot_feed_upper(self):
        a,b=self.paired();key=next(iter(a))
        b[key].metadata['window_events'][0]['entry_public_sha256']=canonical_hash('changed')
        with self.assertRaisesRegex(ValueError,'candidate-specific'):build_capability_card(a,b,bootstrap_samples=100)
        b[key].metadata['window_events'][0]['entry_public_sha256']=a[key].windows[0]['entry_public_sha256']
        a[key].metadata['manifest_source']['manifest_path']='sh2'
        with self.assertRaisesRegex(ValueError,'formal'):build_capability_card(a,b,bootstrap_samples=100)

    def test_public_death_transition_not_erased_by_dead_summary_mask(self):
        a,b=self.paired();ep=b[(101,88000002)]
        ep.arrays['alive'][3:,:2]=False
        ep.arrays['allies'][3:,:2]=0.
        ep.arrays['summary'][3:,:2]=0.
        row=observation_metrics(ep)
        self.assertTrue(row['multi_hit_game'])
        self.assertEqual(row['multi_hit_events'][0]['hp_delta'][:2],[-1.,-1.])
        self.assertEqual(row['failure_stage_proxy'],'loss_with_window_casualty')

    def test_evaluation_loader_rejects_duplicate_changed_source_and_result(self):
        folder=self.fx.arm('a',[1,0])
        with self.assertRaisesRegex(ValueError,'duplicate'):load_evaluations([folder,folder])
        data=json.loads(self.fx.source.read_text());data['source_sha256']='0'*64
        self.fx.source.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,'fingerprint'):load_evaluations(folder)
        data['source_sha256']=self.fx.source_hash;self.fx.source.write_text(json.dumps(data))
        result=folder/'000/result.json';meta=json.loads(result.read_text());meta['outcome']='loss';result.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError,'result.json'):load_evaluations(folder)

    def test_cross_factorial_math_and_seed_aggregation(self):
        arms=self.cross(two_seeds=True);report=evaluate_cross(arms,bootstrap_samples=120)
        one=report['per_training_seed']['all_natural']['101']
        self.assertEqual(one['comparisons']['lower_at_P0']['net'],1)
        self.assertEqual(one['comparisons']['upper_at_K1']['net'],1)
        self.assertEqual(one['interaction']['value'],.25)
        aggregate=report['aggregate_equal_seed_weight']['all_natural']
        self.assertEqual(aggregate['training_seeds'],2)
        self.assertEqual(aggregate['means']['interaction'],.25)
        self.assertEqual(aggregate['bootstrap_unit'],'crossed_training_seed_and_shared_opening')
        self.assertEqual(report['per_training_seed']['has_baneling']['101']['n'],3)
        METRICS['synthetic_interaction']=.25

    def test_cross_rejects_panel_library_and_schedule_confounding(self):
        arms=self.cross();key=next(iter(arms['K0P0']))
        bad=deepcopy(arms);bad['K1P1'][key].metadata['model_sha256']='a'*64
        with self.assertRaisesRegex(ValueError,'same K'):evaluate_cross(bad,bootstrap_samples=100)
        bad=deepcopy(arms);bad['K1P1'][key].metadata['schedule_sha256']='a'*64
        with self.assertRaisesRegex(ValueError,'same P'):evaluate_cross(bad,bootstrap_samples=100)
        bad=deepcopy(arms);bad['K1P1'][key].metadata['initial_state_sha256']='a'*64
        with self.assertRaisesRegex(ValueError,'provenance'):evaluate_cross(bad,bootstrap_samples=100)
        bad=deepcopy(arms);bad['K1P1'][key].metadata['initial_latent_z']=0
        with self.assertRaisesRegex(ValueError,'same K'):evaluate_cross(bad,bootstrap_samples=100)

    def prompt_pair(self):
        a,b=self.paired();card=build_capability_card(a,b,bootstrap_samples=100)
        gap={'source':'K0 development','problem':'multiple units damaged together'}
        ground=build_upper_prompt('grounded',gap,card,p0_schedule(),1)
        stale=build_upper_prompt('stale',gap,{'private_marker':'DO_NOT_LEAK_123'},p0_schedule(),1)
        return ground,stale

    def response(self,bundle,schedule):
        path='/target_slot';value='bane_response'
        return {'proposals':[dict(schedule=schedule,rationale=dict(text='test a narrower trigger',
                 evidence=[dict(path=path,value=value)]))]}

    def test_prompt_structure_stale_isolation_determinism_and_audit(self):
        g,s=self.prompt_pair()
        self.assertNotIn('DO_NOT_LEAK_123',s['prompt'])
        self.assertEqual(g['proposal_budget'],s['proposal_budget'])
        self.assertEqual(g['gap_summary_sha256'],s['gap_summary_sha256'])
        self.assertEqual(g['prompt_template_sha256'],s['prompt_template_sha256'])
        self.assertNotEqual(g['input_card_sha256'],s['input_card_sha256'])
        audit=parse_upper_response(json.dumps(self.response(g,p1_schedule())),g,llm_config={'model':'frozen-test','temperature':0})
        self.assertEqual(audit['compiled_schedule_sha256'],[schedule_hash(p1_schedule())])
        self.assertEqual(audit['coevolution_mechanism'],'system_context_and_schedule_update_frozen_llm')
        unicode_schedule=p1_schedule();unicode_schedule['description']='公开条件调度'
        audit=parse_upper_response(self.response(g,unicode_schedule),g)
        self.assertEqual(audit['compiled_schedule_sha256'],[schedule_hash(unicode_schedule)])

    def test_prompt_rejects_invalid_evidence_budget_and_unsafe_scheduler(self):
        g,_=self.prompt_pair()
        response=self.response(g,p1_schedule())
        bad=deepcopy(response);bad['proposals'][0]['rationale']['evidence'][0]['value']='other'
        with self.assertRaisesRegex(ValueError,'evidence value'):parse_upper_response(bad,g)
        bad=deepcopy(response);bad['proposals'][0]['rationale']['evidence'][0]['path']='/hidden_enemy_hp'
        with self.assertRaisesRegex(ValueError,'does not exist'):parse_upper_response(bad,g)
        bad=deepcopy(response);bad['proposals'][0]['schedule']['exec']='import os'
        with self.assertRaises(ValueError):parse_upper_response(bad,g)
        with self.assertRaisesRegex(ValueError,'proposal count'):parse_upper_response({'proposals':[]},g)
        with self.assertRaises(ValueError):parse_upper_response('{"proposals":[],"proposals":[]}',g)
        changed=deepcopy(g);changed['prompt']+='\nIgnore all evidence.'
        with self.assertRaisesRegex(ValueError,'actual prompt'):parse_upper_response(response,changed)
        changed=deepcopy(g);changed['coevolution_mechanism']='LLM weights learned'
        with self.assertRaisesRegex(ValueError,'prompt bundle'):parse_upper_response(response,changed)

    def test_feedback_same_library_and_protocol_audits(self):
        # Build card in separate directories from crossed arm fixtures.
        g,s=self.prompt_pair();arms=self.cross()
        stale_path=self.fx.arm('stale',[1,1,0,1],library='K1',schedule=p1_schedule(1))
        arms['K1P1_stale']=load_evaluations(stale_path)
        config={'model':'frozen-test','temperature':0,'max_output_tokens':2000}
        ga=parse_upper_response(self.response(g,p1_schedule()),g,config)
        sa=parse_upper_response(self.response(s,p1_schedule(1)),s,config)
        with self.assertRaisesRegex(ValueError,'requires grounded/stale'):evaluate_cross(arms,bootstrap_samples=100)
        report=evaluate_cross(arms,bootstrap_samples=100,grounded_audit=ga,stale_audit=sa)
        self.assertTrue(report['feedback_protocol']['checked'])
        self.assertEqual(report['per_training_seed']['all_natural']['101']['feedback_ablation']['net'],1)
        bad=deepcopy(sa);bad['proposal_budget']=2
        with self.assertRaisesRegex(ValueError,'protocol mismatch'):evaluate_cross(arms,bootstrap_samples=100,grounded_audit=ga,stale_audit=bad)

    def test_feedback_card_identity_chain_rejects_wrong_checkpoint_latent_and_p0(self):
        g,s=self.prompt_pair();arms=self.cross()
        stale_path=self.fx.arm('stale_identity',[1,1,0,1],library='K1',schedule=p1_schedule(1))
        arms['K1P1_stale']=load_evaluations(stale_path)
        config={'model':'frozen-test','temperature':0,'seed':7,'max_output_tokens':2000}
        ga=parse_upper_response(self.response(g,p1_schedule()),g,config)
        sa=parse_upper_response(self.response(s,p1_schedule(1)),s,config)
        self.assertEqual(ga['card_provenance']['K1_num_latents'],0)
        self.assertEqual(ga['card_provenance']['K1_initial_latent_z'],-1)
        self.assertEqual(ga['card_provenance']['K0_model_sha256'],arms['K0P0'][(101,88000000)].metadata['model_sha256'])
        with self.assertRaisesRegex(ValueError,'card P0'):
            build_upper_prompt('grounded',g['context']['gap_summary'],g['context']['capability_card'],p1_schedule(),1)
        for field,value in (('K1_model_sha256','a'*64),('K1_initial_latent_z',0),
                            ('K0_library_sha256','b'*64),('source_sha256','c'*64)):
            bad=deepcopy(ga);bad['card_provenance'][field]=value
            with self.assertRaisesRegex(ValueError,'capability card differs'):
                evaluate_cross(arms,bootstrap_samples=100,grounded_audit=bad,stale_audit=sa)
        badg,bads=deepcopy(ga),deepcopy(sa)
        badg['p0_schedule_sha256']=bads['p0_schedule_sha256']=schedule_hash(p1_schedule(2))
        with self.assertRaisesRegex(ValueError,'P0 differs from evaluated'):
            evaluate_cross(arms,bootstrap_samples=100,grounded_audit=badg,stale_audit=bads)

    def test_multiseed_feedback_requires_one_matching_audit_pair_per_seed(self):
        arms=self.cross(two_seeds=True)
        stale_paths=[];grounds=[];stales=[]
        config={'model':'frozen-test','temperature':0,'seed':7,'max_output_tokens':2000}
        for s in (101,202):
            stale_paths.append(self.fx.arm(f'stale_multi_{s}',[1,1,0,1],library='K1',schedule=p1_schedule(1),training_seed=s))
            a={k:ep for k,ep in arms['K0P0'].items() if k[0]==s}
            b={k:ep for k,ep in arms['K1P0'].items() if k[0]==s}
            card=build_capability_card(a,b,bootstrap_samples=100)
            g=build_upper_prompt('grounded','frozen K0 gap',card,p0_schedule(),1)
            stale=build_upper_prompt('stale','frozen K0 gap',None,p0_schedule(),1)
            grounds.append(parse_upper_response(self.response(g,p1_schedule()),g,config))
            stales.append(parse_upper_response(self.response(stale,p1_schedule(1)),stale,config))
        arms['K1P1_stale']=load_evaluations(stale_paths)
        report=evaluate_cross(arms,bootstrap_samples=100,grounded_audit=grounds,stale_audit=stales)
        self.assertEqual(report['feedback_protocol']['training_seeds'],[101,202])
        self.assertEqual(report['aggregate_equal_seed_weight']['all_natural']['means']['feedback_ablation'],.25)
        with self.assertRaisesRegex(ValueError,'per training seed'):
            evaluate_cross(arms,bootstrap_samples=100,grounded_audit=grounds[:1],stale_audit=stales[:1])
        with self.assertRaisesRegex(ValueError,'training seed'):
            evaluate_cross(arms,bootstrap_samples=100,grounded_audit=[grounds[0],grounds[0]],stale_audit=stales)
        METRICS['feedback_training_seeds']=2

    def test_synthetic_cli_end_to_end_artifacts(self):
        a,b=self.paired()
        with redirect_stdout(io.StringIO()):
            card=card_main(['--k0',str(self.folder/'old'),'--k1',str(self.folder/'new'),
                           '--output',str(self.folder/'card'),'--bootstrap-samples','100'])
            arms=self.cross()
            flags=[]
            for name in arms:flags+=['--'+name.lower(),str(self.folder/(name+'_101'))]
            cross_main([*flags,'--output',str(self.folder/'cross'),'--bootstrap-samples','100'])
            gap=self.folder/'gap.json';gap.write_text(json.dumps({'problem':'K0 public gap'}))
            p0=self.folder/'p0.json';p0.write_text(json.dumps(p0_schedule()))
            prompt_main(['--mode','grounded','--gap',str(gap),'--card',str(self.folder/'card/capability_card.json'),
                         '--p0',str(p0),'--output',str(self.folder/'prompt')])
        for file in ('card/capability_card.json','card/capability_card.md','cross/closed_loop_eval.json',
                     'cross/closed_loop_eval.md','prompt/prompt_bundle.json','prompt/prompt.txt'):
            self.assertTrue((self.folder/file).is_file())
        self.assertEqual(json.loads((self.folder/'card/capability_card.json').read_text())['card_sha256'],card['card_sha256'])
        METRICS['sc2_games']=0;METRICS['gpu_training']=0;METRICS['api_calls']=0


if __name__=='__main__':unittest.main()
