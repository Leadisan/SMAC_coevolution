"""Launch upstream QMIX/MAPPO training with an isolated environment factory.

Upstream learner, replay and update loops are retained. Their periodic random
evaluations are diagnostic only; paper scores require a separate frozen panel.
"""
import argparse,importlib,json,logging,multiprocessing,os,sys,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch,yaml
from common import ROOT,save,digest,runtime_env
from ood_benchmark import FilteredSMACv2Env
from resource_gate import require_idle

class LocalLogger:
 def __init__(self,path):self.path=path;self.console_logger=logging.getLogger('baseline')
 def log_stat(self,key,value,t):
  with self.path.open('a') as f:f.write(json.dumps({'key':key,'value':float(value),'env_steps':int(t)})+'\n')
 def print_recent_stats(self):pass

def environment_factory(**kwargs):
 # Forked workers receive distinct, deterministic reset streams. SC2 instances
 # still share the same frozen map/balance configuration.
 identity=multiprocessing.current_process()._identity
 rank=identity[-1]-1 if identity else 0
 kwargs['seed']=int(kwargs['seed'])+rank
 return FilteredSMACv2Env(**kwargs)

def configuration(a):
 repo='pymarl2' if a.algorithm=='qmix' else 'mappo';src=ROOT/'repos'/repo/'src'
 cfg=yaml.safe_load((src/'config/default.yaml').read_text());cfg.update(yaml.safe_load((src/'config/algs'/('qmix.yaml' if a.algorithm=='qmix' else 'ppo_central_V.yaml')).read_text()))
 for key in ('db_url','db_name','no-mongo'):cfg.pop(key,None)
 cfg.update(seed=a.seed,t_max=a.steps,use_cuda=a.device!='cpu',device='cpu' if a.device=='cpu' else 'cuda',use_wandb=False,use_tensorboard=False,env='sc2wrapped',save_model=True,save_model_interval=min(a.steps,100000),local_results_path=str(a.output),unique_token=a.algorithm+'_'+str(a.seed),test_nepisode=32,test_interval=100000)
 cfg['env_args']={'race':a.race,'study':a.study,'suite':'train','seed':a.seed,'env_balance':'smacv2_original'}
 if a.workers:cfg['batch_size_run']=a.workers
 return src,cfg

def run(a):
 src,cfg=configuration(a)
 if a.prepare_only:
  print(json.dumps({'status':'configuration_only','algorithm':a.algorithm,'config':cfg},indent=2));return
 gate=require_idle();os.environ.update(runtime_env());os.environ['CUDA_VISIBLE_DEVICES']='' if a.device=='cpu' else a.device
 for key in list(os.environ):
  if key.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(key)
 a.output.mkdir(parents=True,exist_ok=False);save(a.output/'configuration.json',cfg);save(a.output/'gate.json',gate)
 sys.path.insert(0,str(src));torch.set_num_threads(1);torch.manual_seed(a.seed);np.random.seed(a.seed)
 from envs import REGISTRY
 REGISTRY['sc2wrapped']=environment_factory
 module=importlib.import_module('run.run' if a.algorithm=='qmix' else 'run')
 log=LocalLogger(a.output/'training_metrics.jsonl');logging.basicConfig(level=logging.INFO)
 start=time.monotonic();module.run_sequential(SimpleNamespace(**cfg),log)
 save(a.output/'training_exit.json',{'status':'training_loop_returned','wall_clock_sec':time.monotonic()-start,'paper_evaluation_complete':False,'config_hash':digest(cfg)})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('algorithm',choices=['qmix','mappo']);p.add_argument('--race',choices=['protoss','terran','zerg'],default='protoss');p.add_argument('--study',choices=['main','generalization'],default='main');p.add_argument('--steps',type=int,default=2000000);p.add_argument('--seed',type=int,default=101);p.add_argument('--device',default='cpu');p.add_argument('--workers',type=int);p.add_argument('--output',type=Path,required=True);p.add_argument('--prepare-only',action='store_true');a=p.parse_args();run(a)
