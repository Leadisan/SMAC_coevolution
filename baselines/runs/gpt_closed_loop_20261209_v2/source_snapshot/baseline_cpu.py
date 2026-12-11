"""Run the upstream learner's train method on a synthetic episode batch.

Each algorithm gets a separate process because upstream modules share names.
Synthetic updates are compatibility evidence, never game-performance evidence.
"""
import argparse,json,sys,hashlib,logging
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import torch
import yaml
from common import ROOT,save

class Logger:
 def __init__(self): self.stats={};self.console_logger=logging.getLogger('cpu')
 def log_stat(self,key,value,t): self.stats[key]=float(value)

def fingerprint(parameters):
 h=hashlib.sha256()
 for p in parameters:h.update(p.detach().cpu().numpy().tobytes())
 return h.hexdigest()

def build(algorithm,overrides=None):
 repo='pymarl2' if algorithm=='qmix' else 'mappo'
 src=ROOT/'repos'/repo/'src';sys.path.insert(0,str(src))
 cfg=yaml.safe_load((src/'config/default.yaml').read_text())
 cfg.update(yaml.safe_load((src/'config/algs'/('qmix.yaml' if algorithm=='qmix' else 'ppo_central_V.yaml')).read_text()))
 for key in ('db_url','db_name','no-mongo'):cfg.pop(key,None)
 cfg.update(n_agents=5,n_actions=11,state_shape=130,obs_shape=92,use_cuda=False,device='cpu',env='sc2wrapped',use_wandb=False,batch_size_run=2)
 if overrides:cfg.update(overrides)
 args=SimpleNamespace(**cfg)
 from components.episode_buffer import EpisodeBatch
 from components.transforms import OneHot
 from controllers import REGISTRY as controllers
 from learners import REGISTRY as learners
 scheme={'state':{'vshape':args.state_shape},'obs':{'vshape':args.obs_shape,'group':'agents'},'actions':{'vshape':(1,),'group':'agents','dtype':torch.long},'avail_actions':{'vshape':(args.n_actions,),'group':'agents','dtype':torch.int},'reward':{'vshape':(1,)},'terminated':{'vshape':(1,),'dtype':torch.uint8},'timed_out':{'vshape':(1,),'dtype':torch.uint8}}
 groups={'agents':5};prep={'actions':('actions_onehot',[OneHot(out_dim=11)])}
 batch=EpisodeBatch(scheme,groups,2,7,preprocess=prep,device=args.device)
 mac=controllers[args.mac](batch.scheme,groups,args);logger=Logger();learner=learners[args.learner](mac,batch.scheme,logger,args)
 return args,mac,learner,batch,logger

def run(algorithm):
 torch.set_num_threads(1);torch.manual_seed(73)
 args,mac,learner,batch,logger=build(algorithm)
 b,t,n,a=2,7,5,11
 avail=torch.ones(b,t,n,a,dtype=torch.int);avail[:,:,:,0]=0
 terminated=torch.zeros(b,t,1,dtype=torch.uint8);terminated[:,-2]=1
 batch.update({'state':torch.randn(b,t,130),'obs':torch.randn(b,t,n,92),'avail_actions':avail,'actions':torch.randint(1,a,(b,t,n,1)),'reward':torch.randn(b,t,1),'terminated':terminated,'timed_out':torch.zeros_like(terminated)})
 batch.data.transition_data['filled'][:,-1]=0
 params=list(mac.parameters())+list((learner.mixer if algorithm=='qmix' else learner.critic).parameters())
 before=fingerprint(params);learner.train(batch,10,1);after=fingerprint(params)
 if before==after:raise AssertionError('upstream learner made no update')
 if not all(torch.isfinite(p).all() for p in params):raise AssertionError('nonfinite parameters')
 if not all(np.isfinite(v) for v in logger.stats.values()):raise AssertionError('nonfinite metrics')
 result={'algorithm':algorithm,'status':'cpu_learner_update_pass','sc2_launched':False,'gpu_used':False,'synthetic_data':True,'learner_class':type(learner).__name__,'before':before,'after':after,'metrics':logger.stats}
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('algorithm',choices=['qmix','mappo']);p.add_argument('--output',type=Path);a=p.parse_args();r=run(a.algorithm)
 if a.output:save(a.output,r)
 print(json.dumps(r,indent=2))
