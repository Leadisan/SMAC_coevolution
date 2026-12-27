"""Exercise four branches, causal ordering and replay, without calling a planner or simulator."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
import unittest
from unittest.mock import patch
from concurrent.futures import Future
from jsonschema import Draft202012Validator
from paper_coev.coev_v10.contracts import augment
from paper_coev.coev_v9.primitives_v9 import extract_live_team_state_v9
from . import study,upper
from .common import STARTS,DIR,read,digest,exact
from .contracts import Route,overlay,selected,executable,validate_task
from .preflight import task
from .test_rl import state,rule
from .test_atlas import example,training
from .panels import identities

class StudyTest(unittest.TestCase):
    def test_failed_allocation_leaves_no_head(self):
        from . import jobs
        with patch.object(jobs,'WAIT',[]), patch.object(jobs,'ACTIVE',{}), \
                patch.object(jobs,'_acquire',side_effect=RuntimeError('gpu telemetry')):
            with self.assertRaisesRegex(RuntimeError,'gpu telemetry'):
                jobs.acquire(dict(tag='fake-train',kind='train'))
            self.assertEqual(jobs.WAIT,[])
            self.assertEqual(jobs.ACTIVE,{})

    def test_protocol(self):
        self.assertEqual(len(identities()),2416)
        self.assertEqual(len({k for s in STARTS for a in study.ARMS for k in study.call_keys(s,a)}),352)
        for s in STARTS:
            self.assertEqual(len(study.base_model(s)['sha']),64)
        self.assertEqual(study.GAMES,9344)
        for i in (1,2,3):
            t=task(i)
            Draft202012Validator(upper.task_schema()).validate(t)
            validate_task(t)
            self.assertEqual(selected(overlay([],str(i),t)),str(i))
        self.assertEqual(executable(task(1)),executable(dict(task(1),name='a new name',metric='spacing')))

    def test_latch_stop_restart(self):
        o,av=state()
        def observed(i):
            return augment(extract_live_team_state_v9(o,av,step_idx=i,first_contact_step=0,opening_cell='wide'),av)
        q=dict(rule('1',0),latch=True,once=False,duration=9,limit=5,
               when=[dict(x='t',op='=',v=0)],until=[dict(x='t',op='=',v=2)])
        rt=Route([q],{'1':dict(task={})},observed(0))
        self.assertEqual([bool(rt.assign(observed(i))) for i in range(5)],[True,True,False,False,False])
        q.update(when=[dict(x='t',op='!=',v=3)])
        rt=Route([q],{'1':dict(task={})},observed(0))
        self.assertEqual([bool(rt.assign(observed(i))) for i in range(5)],[True,True,False,False,True])
        q.update(once=True)
        rt=Route([q],{'1':dict(task={})},observed(0))
        self.assertEqual([bool(rt.assign(observed(i))) for i in range(5)],[True,True,False,False,False])

    def test_gates(self):
        r=lambda active,wins:dict(active=active,paired={'all':{'wins':wins}})
        self.assertEqual(study.gate_choice(dict(tree=r(90,80),constant=r(90,80),direct=r(100,77))),'tree')
        self.assertEqual(study.gate_choice(dict(tree=r(0,81),constant=r(2,81),direct=r(30,72))),'direct')

    def test_synthetic_end_to_end(self):
        from .report import check_probes,EXTRA,COMMON
        from . import treefit,viability
        lock=Lock()
        prompts={}
        replay=set()
        def oracle(name,prompt,schema,verify=None,**options):
            fingerprint=digest([prompt,schema])
            if options['replay']:
                self.assertEqual(prompts[name],fingerprint)
                replay.add(name)
            else:
                self.assertNotIn(name,prompts)
                prompts[name]=fingerprint
            self.assertNotIn('HIDDEN',prompt)
            text='synthetic fixture'
            if name.startswith('survey_'):
                x=dict(observations=text,hypotheses=text,selection=text,requests=[dict(source='base' if 'base' in schema['properties']['requests']['items']['properties']['source']['enum'] else 'r2_old',index=0)])
            elif name.startswith('select_'):
                x=dict(choice='new',evidence=text,role_change=text,interaction=text,next_gap=text)
                if 'practice' in schema['properties']:x['practice']='new';x['practice_evidence']=text
            elif name.startswith('continue_'):
                self.assertIn('"primary":"at8"',prompt)
                self.assertIn('"exit4":',prompt)
                x=dict(choice='a',gain=text,opportunity=text,partner_cost=text,falsifier=text)
            elif name.startswith('deploy_'):
                x=dict(insert=task(int(name[-1]))['rules'],edited=[],diagnosis=text,interaction=text,risks=text)
            else:
                x=dict(a=task(int(name[-1])),b=task(1))
                if '_forecast_' not in name:
                    self.assertIn('actual_performance' if name.startswith('draft_') else 'replayed',prompt)
                    x['a']['reward']['trade']=7
                else:
                    self.assertNotIn('actual_performance',prompt)
                    self.assertNotIn('train2',prompt)
            Draft202012Validator(schema).validate(x)
            if verify:verify(x)
            return x
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            def submit(j):
                folder=root/j['tag']
                if j['kind']=='train':
                    rec=dict(training(),stats=dict(updates=1,inactive=False),snapshots=dict(late=dict(ckpt='synthetic',steps=j['steps'],sha=digest(j))))
                else:
                    self.assertEqual(j['kind'],'dev')
                    rec=dict(episodes=[example(i,True,'3' if '3' in j['lib'] else '2' if '2' in j['lib'] else None) for i in range(8)])
                with lock:
                    exact(folder/'job.json',j)
                    exact(folder/'result.json',rec)
                f=Future()
                f.set_result(folder/'result.json')
                return f
            fake=lambda *args,**kwargs:dict(exact_inputs=True,skills={k:dict(games=8) for k in '123'})
            fix=lambda v,k:dict(tree={'mode':'skip'},best={'mode':'direct'},evidence={})
            with patch.multiple(study,JOBS=root,run_dir=lambda s:root/'fixture',
                                log=lambda *args,**kwargs:None,submit=submit),patch.object(upper,'infer',oracle),                  patch.multiple(viability,validate_new=fake,validate_edit=fake,measure=fake),patch.multiple(study.opportunities,summarize=fake,training_summary=fake),patch.object(treefit,'fit',fix):
                study.seed_run(7100)
                self.assertEqual(len(prompts),44)
                self.assertEqual(set(prompts),{k for a in study.ARMS for k in study.call_keys(7100,a)})
                study.seed_run(7100,True)
                self.assertEqual(set(prompts),replay)
                plans=read(root/'fixture'/'plans.json')
                self.assertEqual(set(plans),set((*COMMON,*EXTRA)))
                check_probes(plans)
                for a in study.ARMS:
                    j=read(study.path(7100)/f'{a}_r3_job.json')['training']
                    self.assertEqual(selected(j['plan']),'123' if a in 'BD' else '3')
                    self.assertEqual(j['lib']['3']['task']['reward']['trade'],7 if a in 'CD' else 4)
                f=study.path(7100)/'D_plan2.json'
                f.write_text('{}')
                with self.assertRaisesRegex(Exception,'lineage drift'):study.seed_run(7100,True)
