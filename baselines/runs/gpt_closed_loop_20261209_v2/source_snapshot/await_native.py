"""Execute the authorized native stages once the existing experiment releases SC2.

This one-shot dependency waiter never kills or edits the previous experiment.
"""
import argparse,json,os,subprocess,sys,time,fcntl,traceback
from pathlib import Path
from common import ROOT,runtime_env,save,file_hash
from resource_gate import active_experiments

def run(a):
 if Path(a.name).name!=a.name:raise ValueError('queue name must be one directory name')
 logdir=ROOT/'runs'/a.name;logdir.mkdir(exist_ok=a.resume,parents=True)
 lock=(logdir/'process.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 def status(value):
  value.update(pid=os.getpid(),unix_time=time.time());tmp=logdir/'status.tmp';tmp.write_text(json.dumps(value,indent=2));tmp.replace(logdir/'status.json')
 commands=[
  [sys.executable,'-B',str(ROOT/'native_smoke.py'),'--output',str(logdir/'native_smoke.json')],
  [sys.executable,'-B',str(ROOT/'closed_loop.py'),'--output',str(logdir/'closed_loop'),'--initial-plan',str(ROOT/'runs/gpt_initial_team_v1/response.json'),'--steps',str(a.steps),'--dev-games',str(a.dev_games),'--test-games',str(a.test_games)],
 ]
 queue={'commands':commands,'gate':'no L-13 or SC2 processes; host namespace required','max_wait_hours':a.max_wait_hours,'pid':os.getpid()}
 if (logdir/'queue.json').exists():
  old=json.loads((logdir/'queue.json').read_text())
  if old['commands']!=commands:raise ValueError('cannot change commands on resume')
 else:save(logdir/'queue.json',queue)
 deadline=time.monotonic()+a.max_wait_hours*3600
 while True:
  state=active_experiments()
  if not state['host_visibility']:raise RuntimeError('host namespace unavailable')
  if not state['active']:break
  value={'status':'waiting_for_existing_experiment','active':state['active']};status(value)
  print(json.dumps({'status':value['status'],'active_count':len(state['active']),'time':time.time()}),flush=True)
  if time.monotonic()>deadline:raise TimeoutError('existing run still active; no SC2 launched')
  time.sleep(30)
 for index,cmd in enumerate(commands):
  exit_path=logdir/f'stage{index}_exit.json'
  if exit_path.exists():
   if json.loads(exit_path.read_text())['code']==0:continue
   raise RuntimeError('previous stage failed; diagnose before launching a new attempt')
  status({'status':'running','stage':index})
  if index==0:save(logdir/'execution_source_hashes.json',{p.name:file_hash(p) for p in ROOT.glob('*.py')})
  print(json.dumps({'status':'starting','stage':index}),flush=True)
  with (logdir/f'stage{index}.log').open('x') as log:
   result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,env=runtime_env(),timeout=a.stage_timeout_hours*3600)
  save(logdir/f'stage{index}_exit.json',{'code':result.returncode})
  if result.returncode:
   status({'status':'failed','stage':index,'exit_code':result.returncode});raise RuntimeError(f'native stage {index} failed; inspect its log')
 save(logdir/'complete.json',{'status':'complete','closed_loop_audit':str(logdir/'closed_loop/final_audit.json')})
 status({'status':'complete'})
 print(json.dumps({'status':'complete','output':str(logdir)}),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--steps',type=int,default=4096);p.add_argument('--dev-games',type=int,default=8);p.add_argument('--test-games',type=int,default=32);p.add_argument('--max-wait-hours',type=float,default=5);p.add_argument('--stage-timeout-hours',type=float,default=3);p.add_argument('--resume',action='store_true');run(p.parse_args())
