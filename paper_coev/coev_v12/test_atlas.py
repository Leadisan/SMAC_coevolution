"""Synthetic panels and an in-memory archive. No runs, models or simulator."""
import hashlib
import io
import json
import unittest
from unittest.mock import patch
import zlib

from . import atlas
from .test_evidence import episode, tel, panel


def example(i, win, key=None, end=18, moved=True):
    e = episode(i, win, key, end=end, moved=moved)
    t = tel(e)
    t['trace'][3]['meta']['targets'] = [0, -1]
    for f in t['trace']:
        f.update(pos=[[1.25, 3.5], [20., 4.]], nearest=[.44, 2.],
                 legal=[1, 0], avail=[126, 62], private='HIDDEN')
    return e


def training(n=1):
    eps = [dict(i=i, win=None if i==n-1 else i%2==0, roster='2s3z', opening_cell='wide_melee',
                entries={'2':3}, parallel_steps=i%3, first_loss=16, steps=18, contact=3,
                env=i%8, start=i*18) for i in range(n)]
    return dict(archive=dict(episodes=eps, path='/HIDDEN/raw'), critic='HIDDEN')


def select(source='base', index=0):
    return dict(source=source, index=index)


class TestAtlas(unittest.TestCase):
    def test_all_outcomes_and_signatures(self):
        old = panel(*(example(i, i in (1, 2)) for i in range(4)))
        new = panel(*(example(i, i in (0, 2), '2', moved=i!=3) for i in range(4)))
        unit = panel(example(11, False), example(12, True))
        data = dict(base=old, new=new, replay=old, unit_old=unit)
        a = atlas.catalog(data, {})
        self.assertEqual(a['lengths'], dict(base=4, new=4, replay=4, unit_old=2))
        self.assertEqual(len(a['eval']), 2)
        p = a['eval'][0]
        self.assertEqual(p['sources'], ['base', 'new', 'replay'])
        self.assertEqual(len(p['rows']), 4)
        words = [x.split() for x in p['rows']]
        self.assertEqual([x[3][0]+x[4][0] for x in words], ['LW','WL','WW','LL'])
        self.assertEqual(words[0], ['0', 'wm', '2s3z', 'L018003999211100999', 'W018003999211121003', '='])
        self.assertEqual(words[3][4][-5:], '21999')  # activation and handoff, same actions
        self.assertNotIn('HIDDEN', json.dumps(a, allow_nan=False))
        self.assertEqual(a, atlas.catalog(data, {}))

    def test_handoff_excludes_dead(self):
        vis = example(1, True, '1', end=8)
        t = tel(vis)
        t['trace'][6]['hp'][0] = 0.
        rows = lambda: atlas.catalog(dict(new=panel(vis)), {})['eval'][0]['rows']
        self.assertTrue(rows()[0].endswith('999910999'))
        t['trace'][6]['hp'][0] = .1
        t['trace'][6]['roles'][0] = '2'
        t['trace'][6]['roles'][1] = '1'
        t['trace'][7]['roles'] = ['2', '1']
        t.update(parallel_steps=2, entries={'1':3, '2':6})
        self.assertTrue(rows()[0].endswith('999936999'))

    def test_pair_identity(self):
        a = example(1, True)
        b = example(1, False)
        b['initial_state_hash'] = 'b'*64
        with self.assertRaises(ValueError):
            atlas.catalog(dict(a=panel(a), b=panel(b)), {})

    def test_chunks_all_indices(self):
        a = atlas.catalog({}, {'train': training(258)})
        self.assertEqual(a['lengths'], {'train':258})
        t = a['training']['train']
        self.assertEqual(t['chunks'][0][:6], [0,256,128,128,0,256])
        self.assertEqual(t['chunks'][1][:6], [256,258,1,0,1,2])
        self.assertEqual(t['first_by_cell_result']['wide_melee/?'][0], 257)
        self.assertNotIn('HIDDEN', json.dumps(a, allow_nan=False))

    def test_every_frame_in_order(self):
        data = dict(base=panel(example(1, False), example(2, True, '2', end=114)))
        out = atlas.retrieve(data, {}, [select(index=i) for i in [1,0,1,0]])
        self.assertEqual([u['case'] for u in out['traces']], ['case2','case1']*2)
        x = out['traces'][0]
        self.assertEqual(len(x['rows']), 115)
        self.assertEqual(x['rows'][3], '3 20 61 2 10 2111 300 10001000 10009999 04402000 0125035020000400 0100 6262')
        self.assertTrue(x['rows'][-1].startswith('114 - - - - '))
        self.assertNotIn('HIDDEN', json.dumps(out, allow_nan=False))

    def test_archive_reader_and_unfinished(self):
        receipt = training(2)
        frames = tel(example(2, False, '2'))['trace']
        for f in frames[:-1]:
            f.update(term=False, reward=1., shaping=-.02, credit=[-.35, 0.])
        frames[-1]['term'] = False
        block = zlib.compress(json.dumps(frames).encode())
        receipt['archive']['episodes'][1].update(offset=0, size=len(block), json_bytes=len(block),
                                                 sha=hashlib.sha256(block).hexdigest())
        from . import archive
        with patch.object(archive.Path, 'open', return_value=io.BytesIO(block)):
            out = atlas.retrieve({}, dict(train=receipt), [select('train',1)])
        t = out['traces'][0]
        self.assertIsNone(t['win'])
        self.assertEqual(t['index'], 1)
        self.assertEqual(len(t['rows']), 19)
        self.assertTrue(t['rows'][0].endswith('1.0 -0.02 -350,0'))
        self.assertNotIn('HIDDEN', json.dumps(out, allow_nan=False))

    def test_reject_invalid_batch_before_read(self):
        d = dict(base=panel(example(1, True)))
        t = dict(train=training())
        for bad in (select('x'), select('../other'), select(index=-1), select(index=True),
                    select(index=1.0), select(index=1), select(None), dict(select(), path='x')):
            with self.assertRaises(ValueError):
                atlas.retrieve(d, t, [select('train'), bad])
        for requests in ([], [select()]*5, {'source':'base'}):
            with self.assertRaises(ValueError):
                atlas.retrieve(d,t,requests)
        with self.assertRaises(ValueError):
            atlas.lengths(d, dict(base=training()))
        with self.assertRaises(ValueError):
            atlas.lengths({'/path':d['base']}, {})


if __name__ == '__main__':
    unittest.main()
