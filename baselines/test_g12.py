import copy,json,unittest
import numpy as np
import torch
from common import ROOT,digest
from ood_benchmark import make_case,panel,heldout_roster,RACES
from skill_ppo import SkillPolicy,gae,update,route
from llm_interface import validate_contract
from scoreboard import paired,wilson,summarize,ood_drops

# Fixture ONLY. Never used as a provider response or a real experimental plan.
def fixture_plan():
 return {'hypothesis':'synthetic test fixture','skills':[{'skill_id':i,'name':str(i),'description':'test','training_weight':w,'entropy_coef':.01,'damage_weight':0.,'survival_weight':0.} for i,w in enumerate([.3,.3,.4])],
 'routing':{'default_skill':0,'low_health_skill':1,'low_health_threshold':.3,'enemy_visible_skill':2,'option_horizon':4},'expected_change':'test'}

class Tests(unittest.TestCase):
 def test_native_construction_without_launch(self):
  from ood_benchmark import FilteredSMACv2Env
  for race in RACES:
   e=FilteredSMACv2Env(race=race)
   self.assertEqual(e.get_env_info()['n_actions'],11)
   self.assertIsNone(getattr(e.env,'_sc2_proc',None));e.close()
 def test_executable_plan_ignores_prose(self):
  from skill_archive import executable_plan
  a=fixture_plan();b=copy.deepcopy(a);b['hypothesis']='different prose'
  self.assertEqual(executable_plan(a),executable_plan(b));b['skills'][0]['entropy_coef']=.03
  self.assertNotEqual(executable_plan(a),executable_plan(b))
 def test_distributions(self):
  ids=set()
  for race in RACES:
   for suite in ['train','development','in_dist_test','ood_roster','ood_spawn']:
    for c in panel(race,suite,100,'generalization'):
     self.assertEqual(c,make_case(race,c['seed'],suite,'generalization'))
     self.assertNotIn(c['case_id'],ids);ids.add(c['case_id'])
     self.assertEqual(heldout_roster(race,c['reset_config']['team_gen']['ally_team']),suite=='ood_roster')
     self.assertEqual(c['geometry']=='surrounded',suite=='ood_spawn')
     pos=np.array(c['reset_config']['ally_start_positions']['item']);self.assertTrue(((pos>=0)&(pos<=32)).all())
 def test_main_not_roster_filtered(self):
  for race in RACES:
   c=panel(race,'main_test',500)
   self.assertTrue(any(heldout_roster(race,x['reset_config']['team_gen']['ally_team']) for x in c))
   self.assertEqual({x['geometry'] for x in c},{'reflect','surrounded'})
 def test_contract(self):
  p=fixture_plan();validate_contract(p);p['skills'][1]['skill_id']=0
  with self.assertRaises(ValueError): validate_contract(p)
 def test_routing(self):
  p=fixture_plan();self.assertEqual(route(p,{'mean_health':.2,'visible_enemies':3}),1)
  self.assertEqual(route(p,{'mean_health':.8,'visible_enemies':3}),2)
 def test_terminal_and_truncated_returns(self):
  rs=[{'reward':1.,'value':.4},{'reward':2.,'value':.7}]
  a,r=gae(rs,0,gamma=1,lam=1);np.testing.assert_allclose(r,[3,2])
  a,r=gae(rs,5,gamma=1,lam=1);np.testing.assert_allclose(r,[8,7])
 def test_real_gradient_and_recurrent_replay(self):
  torch.manual_seed(7);m=SkillPolicy(8,12);h=m.initial_hidden();rs=[]
  for t in range(9):
   o=torch.randn(5,8);s=torch.randn(12);mask=torch.ones(5,11,dtype=torch.bool);mask[:,0]=False;mask[:,4]=False;z=(t//3)%3
   with torch.no_grad():
    dist,h=m(o,z,h,mask);act=dist.sample();lp=dist.log_prob(act);v=float(m.value(s,z))
   self.assertTrue(mask[torch.arange(5),act].all())
   rs.append(dict(obs=o.numpy(),state=s.numpy(),avail=mask.numpy(),action=act.numpy(),old_logp=lp.numpy(),value=v,reward=float(t==8),skill=z,alive=np.ones(5,dtype=bool)))
  stats=update(m,torch.optim.Adam(m.parameters(),lr=.001),[(rs,{'bootstrap':0.})],fixture_plan())
  self.assertNotEqual(stats['before'],stats['after']);self.assertLess(stats['epochs'][0]['replay_error'],1e-5)
  self.assertTrue(all(np.isfinite(x['loss']) for x in stats['epochs']))
 def bundle(self,wins):
  return {'algorithm':'test','commit_sha':'fixture','env_balance':'smacv2_original','suite_name':'test','training_seed':1,'env_steps_budget':100,'obs_mode':'local','prior_source':'scratch','wall_clock_sec':1,'llm_tokens':0,'protocol_hash':'abc','episodes':[{'case_id':str(i),'initial_state_hash':'h'+str(i),'outcome':w,'steps':10} for i,w in enumerate(wins)]}
 def test_paired(self):
  x=paired(self.bundle([False,False,True,True]),self.bundle([True,True,False,True]))
  self.assertEqual((x['gained'],x['lost'],x['net']),(2,1,1));self.assertEqual(x['mcnemar_exact_p'],1.)
  a=self.bundle([True]);b=self.bundle([False]);b['episodes'][0]['initial_state_hash']='other'
  with self.assertRaises(ValueError): paired(a,b)
 def test_no_pseudoreplication(self):
  a=self.bundle([True,False]);b=copy.deepcopy(a);b['training_seed']=2
  r=summarize([a,b])[0];self.assertIsNone(r['pooled_binomial_ci']);self.assertEqual(r['std_across_training_seeds'],0)
  with self.assertRaises(ValueError):summarize([a,a])
 def test_ood_drop_requires_same_checkpoint(self):
  a=self.bundle([True,True]);b=self.bundle([True,False]);a['suite_name']='in_dist_test';b['suite_name']='ood_roster'
  with self.assertRaises(ValueError):ood_drops([a,b])
  a['checkpoint_hash']=b['checkpoint_hash']='frozen'
  self.assertEqual(ood_drops([a,b])[0]['delta_ood_drop'],.5)
  b['checkpoint_hash']='other'
  with self.assertRaises(ValueError):ood_drops([a,b])
if __name__=='__main__': unittest.main(verbosity=2)
