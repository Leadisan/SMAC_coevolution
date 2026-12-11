"""Real SC2 reset/action/terminal/replay probe, gated against active L-13."""
import argparse,json,os,time
import numpy as np
from pathlib import Path
from common import ROOT,save,runtime_env
from resource_gate import require_idle
from ood_benchmark import FilteredSMACv2Env,panel

def run(output,allow_concurrent_cpu=False):
 gate=require_idle(allow_concurrent_cpu);os.environ.update(runtime_env());rows=[]
 for race in ['protoss','terran','zerg']:
  cases=panel(race,'development',1); e=FilteredSMACv2Env(race=race,suite='development',cases=cases,seed=0)
  try:
   e.reset();dims=e.get_env_info();rng=np.random.default_rng(1);done=False;steps=0;restarts=e.force_restarts
   while not done:
    avail=e.get_avail_actions();actions=[int(rng.choice(np.flatnonzero(mask))) for mask in avail]
    reward,done,info=e.step(actions);steps+=1
    if e.force_restarts!=restarts:raise RuntimeError('SC2 restarted during smoke; this is not a valid completed game')
   e.save_replay()
   rows.append({'race':race,'dimensions':dims,'actual_initial':e.audit,'steps':steps,'outcome':bool(info.get('battle_won',False))})
  finally:e.close()
 save(output,{'status':'complete','games':rows,'gate':gate})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--allow-concurrent-cpu',action='store_true');a=p.parse_args();run(a.output,a.allow_concurrent_cpu)
