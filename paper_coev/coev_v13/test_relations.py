"""A shared-target pair is identified from public geometry only."""
import unittest
import numpy as np
from .contracts import relations
from .test_legacy import frame

class Bindings(unittest.TestCase):
    def test_secondary_excludes_core_and_primary(self):
        s=frame(6,0)
        s['xy']=np.array([[1,1],[2,1],[8,1],[9,2],[7,8]],float)
        s['enemy_positions']=np.array([[0,1],[8,4],[8,1],[1,1],[3,1]],float)
        s['shoot'][:]=False
        s['shoot'][:2,0]=True
        s['shoot'][2:4,1]=True
        s['visible'][:]=[1,1,0,0,0]
        s['enemy_hp'][:]=[.1,.5,.1,0,0]
        s['vit'][:]=[1.,.25,.75,1.,1.]
        r=relations(s)
        self.assertEqual(s['pair_target'],0)
        self.assertTrue(r['duo_lead'][1] and r['duo_cover'][0])
        self.assertEqual(r['pair_gap'],1.)
        self.assertAlmostEqual(r['secondary_gap'],5**.5)
        s['visible'][1]=False
        self.assertEqual(relations(s)['secondary_gap'],100.)
        s['shoot'][1,0]=False
        self.assertEqual(relations(s)['lead_vit'],-1.)
        self.assertEqual(s['pair_target'],-1)
