"""Frozen capability configurations; no SC2 launch at import or panel generation.

Original SMACv2 unit/action semantics. The main and OOD studies have different
training distributions and MUST NOT share an unfiltered pretrained checkpoint.
"""
import argparse,copy,json,random
from collections import Counter
from pathlib import Path
import numpy as np
from common import ROOT,PROJECT,digest,save
RACES={'protoss':(['stalker','zealot','colossus'],[.45,.45,.10],'stalker','colossus'),
       'terran':(['marine','marauder','medivac'],[.45,.45,.10],'marine','medivac'),
       'zerg':(['zergling','baneling','hydralisk'],[.45,.10,.45],'hydralisk','baneling')}
OFFSETS={'train':100000,'development':200000,'main_test':300000,'in_dist_test':400000,'ood_roster':500000,'ood_spawn':600000}
def heldout_roster(race,team):
 _,_,core,special=RACES[race]; c=Counter(team)
 return c[special]>=2 or c[core]==0

def make_case(race,seed,suite,study='main'):
 if suite not in OFFSETS or study not in ('main','generalization'): raise ValueError('invalid suite/study')
 if study=='main' and suite in ('in_dist_test','ood_roster','ood_spawn'): raise ValueError('use generalization study')
 if study=='generalization' and suite=='main_test': raise ValueError('use main study')
 r=np.random.default_rng(seed); types,weights,_,_=RACES[race]
 for attempt in range(10000):
  team=r.choice(types,5,p=weights).tolist()
  if race=='terran' and set(team)=={'medivac'}: continue
  if race=='zerg' and set(team)=={'baneling'}: continue
  if study=='generalization' and heldout_roster(race,team)!=(suite=='ood_roster'): continue
  break
 else: raise RuntimeError('roster sampling exhausted')
 geometry=('surrounded' if r.random()>.5 else 'reflect') if study=='main' else ('surrounded' if suite=='ood_spawn' else 'reflect')
 # Exact implementations of the upstream position distributions with explicit RNG.
 if geometry=='reflect':
  ally=r.uniform([0,0],[15,32],size=(5,2)); enemy=ally.copy(); enemy[:,0]=32-ally[:,0]
 else:
  ally=np.tile([16.,16.],(5,1)); enemy=np.zeros((5,2))
  groups=int(r.integers(1,5)); membership=r.multinomial(5,np.ones(groups)/groups)
  distances=r.uniform(size=groups); diagonals=r.choice(4,groups,replace=False)
  inner=np.array([[14,14],[14,18],[18,18],[18,14]])
  outer=np.array([[0,0],[0,32],[32,32],[32,0]])
  start=0
  for n,t,k in zip(membership,distances,diagonals):
   enemy[start:start+n]=inner[k]*t+outer[k]*(1-t); start+=n
 config={'team_gen':{'ally_team':team,'enemy_team':team.copy(),'id':0},'ally_start_positions':{'item':ally.tolist(),'id':0},'enemy_start_positions':{'item':enemy.tolist(),'id':0}}
 identity={'race':race,'seed':int(seed),'study':study,'suite':suite,'geometry':geometry,'reset_config':config}
 return {**identity,'case_id':digest(identity)}

def panel(race,suite,count=300,study='main'):
 start=OFFSETS[suite]+list(RACES).index(race)*1000000+(10000000 if study=='generalization' else 0)
 return [make_case(race,start+i,suite,study) for i in range(count)]

def env_config(race,seed=0):
 # Same upstream config reused for all methods; source hash locked separately.
 import yaml
 p=ROOT/'repos/pymarl2/src/config/envs'/('sc2_gen_'+race+'.yaml')
 d=yaml.safe_load(p.read_text())['env_args']; d['seed']=int(seed)
 d['game_version']='4.10'; d['replay_dir']=str(ROOT/'runs/replays')
 return d

class FilteredSMACv2Env:
 """Inject full frozen reset config BEFORE reset, check actual roster after reset.
 No rejection of completed episodes or algorithm-dependent panel selection.
 The actual initial-state signature must match between paired algorithms.
 """
 def __init__(self,race='protoss',suite='train',study='main',seed=101,cases=None,env_balance='smacv2_original',**kwargs):
  if env_balance!='smacv2_original':
   raise NotImplementedError('native requires separately validated ReplayableEnv adapter; never silently substitute original')
  self.race,self.suite,self.study,self.training_seed=race,suite,study,int(seed)
  if not 0<=self.training_seed<10000: raise ValueError('training seed must be in [0,10000)')
  self.cases=cases; self.index=0; self.audit=None
  from smacv2.env.starcraft2.starcraft2 import StarCraft2Env
  from smacv2.env.starcraft2.maps.smac_maps import SMACMap
  SMACMap.directory=str(ROOT/'repos/smacv2/smacv2/env/starcraft2/maps/SMAC_Maps')
  config=env_config(race,seed); config.update(kwargs)
  for key,value in config['capability_config'].items():
   if isinstance(value,dict): value.update(n_units=5,n_enemies=5,env_key=key)
  self.env=StarCraft2Env(**config)
 def reset(self):
  if self.cases is not None:
   if self.index>=len(self.cases): raise StopIteration('fixed panel exhausted')
   case=self.cases[self.index]
  else:
   if self.index>=1000000: raise ValueError('training seed namespace exhausted')
   offset=1000000000000+(100000000000 if self.study=='generalization' else 0)+list(RACES).index(self.race)*10000000000
   case=make_case(self.race,offset+self.training_seed*1000000+self.index,self.suite,self.study)
  if case['race']!=self.race or case['suite']!=self.suite or case['study']!=self.study: raise ValueError('case protocol mismatch')
  self.index+=1
  cfg=copy.deepcopy(case['reset_config'])
  for key in ('ally_start_positions','enemy_start_positions'): cfg[key]['item']=np.asarray(cfg[key]['item'],dtype=float)
  result=self.env.reset(cfg)
  expected=Counter(case['reset_config']['team_gen']['ally_team'])
  signatures={};tag_ids={int(u.tag):f'{side}:{i}' for side,units in [('ally',self.env.agents),('enemy',self.env.enemies)] for i,u in units.items()}
  for side,units,mapping in [('ally',self.env.agents,self.env.ally_unit_map),('enemy',self.env.enemies,self.env.enemy_unit_map)]:
   rev={int(v):k for k,v in mapping.items()}; actual=[rev[int(u.unit_type)] for u in units.values()]
   if Counter(actual)!=expected: raise RuntimeError('actual roster does not match frozen case')
   signatures[side]=[{'unit':rev[int(u.unit_type)],'x':round(u.pos.x,5),'y':round(u.pos.y,5),'hp':u.health,'shield':u.shield,'energy':u.energy,'weapon_cooldown':u.weapon_cooldown,'facing':round(u.facing,5),'orders':[{'ability':int(o.ability_id),'target':tag_ids.get(int(o.target_unit_tag)),'x':round(o.target_world_space_pos.x,5),'y':round(o.target_world_space_pos.y,5)} for o in u.orders]} for _,u in sorted(units.items())]
  self.audit={'case_id':case['case_id'],'case':case,'initial_state_hash':digest(signatures),'actual_initial':signatures,'env_balance':'smacv2_original'}
  return result
 def __getattr__(self,name): return getattr(self.env,name)

def main():
 p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True); p.add_argument('--count',type=int,default=300); a=p.parse_args()
 allcases=[]
 for race in RACES:
  for study,suites in [('main',['development','main_test']),('generalization',['development','in_dist_test','ood_roster','ood_spawn'])]:
   for suite in suites: allcases.extend(panel(race,suite,a.count,study))
 assert len({c['case_id'] for c in allcases})==len(allcases)
 save(a.output,{'schema':'paired-smacv2-panels-v1','cases':allcases,'sha256':digest(allcases),'count_per_race_suite':a.count})
 print(len(allcases),digest(allcases))
if __name__=='__main__': main()
