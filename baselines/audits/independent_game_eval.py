"""Reset the entire SC2 game between fixed cases to remove cross-episode carryover."""
import sys,json
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(BASE))
import numpy as np
from ood_benchmark import FilteredSMACv2Env
from skill_ppo import play
from common import save,digest

class IndependentGameEnv(FilteredSMACv2Env):
 def __init__(self,**kwargs):
  super().__init__(**kwargs)
  # SMAC's default _restart kills units but preserves game timers. A new game
  # resets those timers while retaining one SC2 process and the configured seed.
  self.env._restart=lambda:self.env._controller.restart()

def evaluate_fresh(model,plan,cases,out,fixed_skill=None):
 out=Path(out);out.mkdir(parents=True,exist_ok=False)
 env=IndependentGameEnv(race=cases[0]['race'],suite=cases[0]['suite'],study=cases[0]['study'],seed=0,cases=cases)
 rows=[]
 try:
  for index in range(len(cases)):
   _,row=play(env,model,plan,np.random.default_rng(0),fixed_skill=fixed_skill)
   row['actual_initial']=env.audit['actual_initial'];row['reset_protocol']='SC2_RequestRestartGame_between_cases'
   rows.append(row);save(out/f'episode_{index:04d}.json',row)
   print(json.dumps({'phase':'fresh_game_evaluation','arm':out.name,'episode':index,'win':row['outcome']}),flush=True)
 finally:env.close()
 result={'episodes':rows,'wins':sum(r['outcome'] for r in rows),'games':len(rows),'win_rate':sum(r['outcome'] for r in rows)/len(rows),'policy_hash':model.fingerprint(),'plan_hash':digest(plan),'reset_protocol':'SC2_RequestRestartGame_between_cases'}
 save(out/'evaluation.json',result);return result
