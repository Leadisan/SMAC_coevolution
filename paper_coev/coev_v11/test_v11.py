import unittest
import numpy as np
from .common import DIR,STARTS,read,digest
from .study import base_model,make_training,measure_jobs,plans_for
from .contracts import uniform,add,retain,KEYS,CELLS,credit
from .preflight import task
from .evidence import codes,diagnosis,pairs,matrix,route
from .panels import identities
from .policy import Option,prior
import torch

class Checks(unittest.TestCase):
    def test_plans(self):
        self.assertEqual(codes(KEYS),['','M','F','R','MF','MR','FR','MFR'])
        p=uniform('MF')
        p['tight_giant']='F'
        a=add(p,'R')
        self.assertEqual(a['wide_melee'],'MFR')
        self.assertEqual(a['tight_giant'],'FR')
        self.assertEqual(retain(a,'MF'),p)
    def test_credit(self):
        z=np.zeros(5)
        s=dict(visible=np.ones(5,bool),enemy_hp=np.ones(5),vit=np.ones(5),alive=np.ones(5,bool),
            last=z,goal=np.arange(5),nearest_en_dist=z)
        n=dict(visible=np.ones(5,bool),enemy_hp=np.array([1.,.5,0.,1.,1.]),alive=s['alive'],vit=s['vit'],nearest=z)
        n['visible'][2]=False
        q=task('R')
        q['reward'].update(focus=0,fire=0)
        x=credit(s,n,np.ones(5,bool),np.arange(6,11),'R',q)
        self.assertEqual(x[0],0)
        self.assertGreater(x[1],0)
        self.assertEqual(x[2],0)
    def test_parity(self):
        a=read(DIR/'preflight/trial1_1/plain.json')
        b=read(DIR/'preflight/trial1_1/neutral.json')
        self.assertEqual(pairs(b,a)['groups']['all']['changed'],0)
        self.assertEqual(route({'':a,'MFR':b},uniform('MFR'))['wins'],a['wins'])
        digest(diagnosis(a))
        digest(matrix({'':a,'MFR':b,'FR':b},uniform(),'M'))
    def test_cost(self):
        base=base_model(4100)
        history=[]
        lib={}
        plan=uniform()
        for i,k in enumerate('MRF',1):
            q=dict(task(k),skill=k)
            j=make_training(4100,base,lib,plan,i,q)
            self.assertEqual(j['learner'],k)
            self.assertTrue(set(j['lib'])==set(lib)|{k})
            lib[k]=dict(task=q,ckpt='test',sha='test')
            grid,unit=measure_jobs(4100,base,lib,plan,i,k)
            self.assertEqual(len(grid),2**i)
            self.assertEqual(unit['old']['plan'],plan)
            plan=add(plan,k)
            history.append(dict(plan=plan))
        e=dict(plan=plan,lib=lib,replay=lib,history=history)
        self.assertEqual(len(plans_for(e,e)),14)
    def test_fresh(self):
        excluded=identities()
        self.assertEqual(len(excluded),1392)
        for s in STARTS:
            base_model(s)
            for name in ['bc_init/bc_receipt','s1a_atomic/receipt','s1b_coop/receipt']:
                r=read(DIR.parent/'bicoskill_v10_1m_s3100'/'seeds'/f's{s-1000}'/'stage1_kbase'/(name+'.json'))
                self.assertFalse(excluded.intersection(x for b in r['resets'] for x in b))
if __name__=='__main__':unittest.main()
