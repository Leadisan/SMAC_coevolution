"""Small deterministic public histories and genuine compressed archive records."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from paper_coev.coev_v13.archive import TrainingArchive
from .opportunities import summarize, training_summary


def frame(t, end=False):
    return dict(step=t, roles=[] if end else ['base']*5, hp=[1.]*5, alive=5, radius=2., types=[0,0,1,1,2],
                ready=0, joint=0, legal=[0]*5, enemy=[-1.]*5, prefix='a'*16,
                obs='b'*16, commands=[] if end else [1]*5)


def game(i, won, length=5):
    return dict(case_id=f'case_{i}', seed=i, initial_state_hash=f'{i:064x}', strict_restart=True,
                won=int(won), ep_len=length, planner_telemetry=dict(
                    trace=[frame(t, end=t==length) for t in range(length+1)]))


def panel(games):
    return dict(episodes=games, steps=dict(dev_eval=sum(e['ep_len'] for e in games), test_eval=0))


def path(g):
    return g['planner_telemetry']['trace']


def intervene(g):
    frames = path(g)
    frames[1]['roles'][0] = '2'
    frames[1]['commands'][0] = 3
    for f in frames[2:4]:
        f.update(ready=1, joint=1, legal=[0,1,0,0,0], enemy=[1.]+[-1.]*4)
        f['commands'][1] = 6
        f['roles'][1] = '1'


def fields(out, *keys):
    values = out
    for k in keys:
        values = values[k]
    return dict(zip(out['columns'], values, strict=True))


class OpportunityTests(unittest.TestCase):
    def test_novel_and_lost_all_results_and_persistence(self):
        pairs = [(1,1), (0,0), (0,1), (1,0)]
        old = [game(i,a) for i,(a,_) in enumerate(pairs)]
        new = [game(i,b) for i,(_,b) in enumerate(pairs)]
        for a,b in zip(old,new):
            intervene(b)
            path(a)[2]['radius'] = 7.
        before = deepcopy(new)
        out = summarize(panel(old), panel(new), '2')
        self.assertEqual(new, before)
        self.assertEqual(out['new_only']['rows'],
                         [[[5,5,0,1,1,1],0,4,[1,1,1,1],4,8,4,[0,1,2,2]]])
        self.assertEqual(out['old_only']['rows'],
                         [[[5,5,2,0,0,0],4,0,[1,1,1,1],4,4,0,[0,1,2,1]]])
        self.assertEqual(out['new_only']['absent_across_opposite_panel'],1)
        for i, outcome in enumerate(('WW','LL','LW','WL')):
            self.assertEqual(out['first_examples'][outcome]['index'],i)
            row = fields(out,'games',outcome)
            for name in ('n','active','focal','gained','lost','owner','command_by8',
                         'added_target','to_base'):
                self.assertEqual(row[name],1)
        json.dumps(out,allow_nan=False)

    def test_tail_and_no_false_peer_effect_on_original_slot(self):
        a,b = game(0,False,2),game(0,True)
        intervene(b)
        out = summarize(panel([a]),panel([b]),'2')
        row = fields(out,'games','LW')
        self.assertEqual((row['new_tail'],row['gained'],row['peer']),(1,0,0))
        self.assertEqual(out['new_only']['rows'][0][4:7],[0,0,0])
        a,b = game(0,False),game(0,True)
        path(b)[1]['roles'][0] = '2'
        path(b)[1]['commands'][0] = 5
        path(b)[2]['roles'][0] = '1'
        path(b)[2]['commands'][0] = 3
        out = summarize(panel([a]),panel([b]),'2')
        row = fields(out,'games','LW')
        self.assertEqual((row['to_other'],row['command'],row['owner']),(1,0,0))

    def test_exclusive_within_pair_and_already_seen_earlier(self):
        old = [game(i,True) for i in range(3)]
        new = deepcopy(old)
        for b in new:
            intervene(b)
        old[1] = deepcopy(new[1])
        for e in (old[2],new[2]):
            path(e)[0] = dict(path(new[0])[2],step=0)
        out = summarize(panel(old),panel(new),'2')
        self.assertEqual(out['new_only']['absent_across_opposite_panel'],0)
        self.assertEqual(out['new_only']['rows'][0][1:4],[2,3,[1,0,0,0]])
        self.assertEqual(fields(out,'games','WW')['gained'],1)

    def test_whole_group_exit_is_not_a_peer_effect(self):
        a,b = game(0,True),game(0,True)
        intervene(b)
        path(b)[1]['roles']=['2']*5
        path(b)[2].update(legal=[1,1,0,0,0],ready=2,joint=2)
        out=summarize(panel([a]),panel([b]),'2')
        self.assertEqual(fields(out,'games','WW')['peer'],0)
        r=out['release_by_type']['stalker']
        self.assertEqual((r['slots'],r['gain'],r['loss'],r['to_option']),(2,2,0,1))
        json.dumps(out,allow_nan=False)

    def test_nonfocal_changes_and_ambiguous_prefix(self):
        old = [game(i,True) for i in range(4)]
        new = deepcopy(old)
        for e in new[:3]:
            intervene(e)
        path(new[0])[1]['obs']='c'*16
        path(new[1])[1]['commands'][1]=4
        path(new[2])[0]['commands'][1]=4
        out=summarize(panel(old),panel(new),'2')
        c=fields(out,'games','WW')
        self.assertEqual([c[k] for k in ('same','unaligned','other','mixed','focal')],[1,1,1,1,0])
        self.assertEqual(out['new_only']['rows'],[])
        self.assertEqual(fields(summarize(panel(old),panel(old),'3'),'games','WW')['active'],0)

    def test_wrong_panel_or_case(self):
        a=panel([game(1,True)])
        with self.assertRaises(ValueError):
            summarize(a,panel([game(2,True)]),'2')
        with self.assertRaises(ValueError):
            summarize(a,dict(a,steps={'test_eval':1}),'2')


def receipt(path, active=True):
    writer=TrainingArchive(path,8)
    obs=np.zeros((5,3),np.float32)
    for r in range(2):
        for w in range(8):
            fs=[frame(i,end=i==4) for i in range(5)]
            if active and r:
                fs[0]['roles'][0]='1'
                fs[1]['roles'][0]='3'
                fs[2]['roles'][0]='1'
                if w<4:
                    fs[0]['roles'][1]='2'  # separated from skill 3
                else:
                    fs[1]['roles'][1]='2'  # simultaneous, no transfer
            entries={}
            for f in fs[:-1]:
                for k in set(f['roles'])-{'base'}:
                    entries.setdefault(k,f['step'])
                writer.transition(w,f,obs,0.,0.,np.zeros(5))
            data=dict(trace=fs,opening_cell='wide_melee',roster='2s3z',entries=entries,
                      contact=None,first_loss=None,parallel_steps=int(bool(active and r)))
            writer.finish(w,data,obs,None if r and w==7 else bool(w%2))
    stats=dict(steps=64,episodes=15,wins=7,fallback_resets=1)
    return dict(stats=stats,archive=writer.seal(stats),steps=dict(skill_train=64,test_eval=0))


class TrainingExposureTests(unittest.TestCase):
    def test_distinguish_cooccurrence_and_order(self):
        with TemporaryDirectory() as d:
            out=training_summary(receipt(Path(d)/'public.episodes'),'3')
        c=fields(out,'complete','counts_layout')
        self.assertEqual([c[k] for k in ('episodes','active','1_both','1_before','1_into',
                                         '1_back','1_parallel','2_both','2_separate')],
                         [4,4,4,4,4,4,0,4,4])
        l=fields(out,'complete','layout')
        self.assertEqual((l['2_before'],l['2_parallel'],l['2_parallel_frames'],l['2_into']),
                         (0,2,2,0))
        self.assertEqual(fields(out,'complete','common_start')['active'],0)
        self.assertEqual(fields(out,'complete','natural')['episodes'],1)
        self.assertIsNone(fields(out,'cut','natural')['wins'])
        self.assertEqual(out['first_complete_index']['2_parallel'],12)
        self.assertEqual(out['fallback_resets'],1)
        json.dumps(out,allow_nan=False)

    def test_no_interactions_and_corrupt_frame(self):
        with TemporaryDirectory() as d:
            data=receipt(Path(d)/'empty.episodes',active=False)
            for key in ('1','2','3'):
                self.assertFalse(training_summary(data,key)['first_complete_index'])
            p=Path(d)/'public.episodes'
            r=receipt(p)
            with p.open('r+b') as f:
                f.seek(r['archive']['episodes'][8]['offset'])
                f.write(b'bad')
            with self.assertRaisesRegex(ValueError,'training episode hash'):
                training_summary(r,'3')


if __name__ == '__main__':
    unittest.main()
