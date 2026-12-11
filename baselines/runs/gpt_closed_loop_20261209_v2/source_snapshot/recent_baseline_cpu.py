"""Independent-process compatibility checks for recent baseline implementations."""
import argparse,copy,json,sys,ast
from pathlib import Path
from types import SimpleNamespace
import numpy as np,torch,yaml
from ruamel.yaml import YAML
from common import ROOT,save
from baseline_cpu import fingerprint

def dmawm():
 src=ROOT/'repos/dmawm';sys.path.insert(0,str(src))
 import elements
 from world_model import MAWorldModel
 from actor_critic.actor import Actor
 from actor_critic.critic import Critic
 d=YAML(typ='safe').load((src/'configs/trainer_configs/dreamer.yaml').read_text())
 d['train'].update(share_actors=True,share_critics=True,imagination_steps=4)
 d['critic']['use_critic_transformer']=True
 cfg=elements.Config(d);wm=MAWorldModel(cfg,(92,),11,5,torch.device('cpu'));actor=Actor(cfg,11);critic=Critic(cfg)
 target=copy.deepcopy(critic);actors=[actor]*5;critics=[critic]*5
 t,b,n=7,2,5;r=np.random.default_rng(13)
 first=np.zeros((t,b,1),bool);first[0]=True
 samples={'obs':r.normal(size=(t,b,n,92)).astype('f'),'prev_actions':np.eye(11,dtype='f')[r.integers(11,size=(t,b,n))],'prev_log_probs':np.full((t,b,n,11),-np.log(11),dtype='f'),'rewards':r.normal(size=(t,b,n,1)).astype('f'),'is_first':first,'agent_mask':np.ones((t,b,n,1),dtype='f'),'terminated':np.zeros((t,b,1),bool),'truncated':np.zeros((t,b,1),bool)}
 before=fingerprint(wm.parameters());metrics=wm.update(samples,actors,critics,[target]*5);after=fingerprint(wm.parameters())
 with torch.no_grad():latent=torch.stack(wm.observe(samples['obs'],samples['prev_actions'],first),0).detach()
 am=actor.ppo_update(latent,torch.ones(t,b,n,1),torch.zeros(t,b,n,dtype=torch.long),torch.ones(t,b,n,1))
 assert before!=after
 return {'status':'cpu_world_model_and_actor_update_pass','world_model_metrics':metrics,'actor_metrics':dict(am),'before':before,'after':after,'scope':'official world-model update and shared actor PPO update; complete environment runner not validated'}

class DotDict(dict):
 def __getattr__(self,k):return self[k]
 def __setattr__(self,k,v):self[k]=v
def dot(d):return DotDict({k:dot(v) if isinstance(v,dict) else v for k,v in d.items()})

def r3dm():
 src=ROOT/'repos/r3dm/ACORM_QMIX';sys.path.insert(0,str(src))
 from algorithm.r3dm import R3DM_Agent
 # Parse only literal argparse defaults; never execute the upstream main script.
 args={}
 for node in ast.walk(ast.parse((src/'main.py').read_text())):
  if not isinstance(node,ast.Call) or not isinstance(node.func,ast.Attribute) or node.func.attr!='add_argument':continue
  if not node.args or not isinstance(node.args[0],ast.Constant):continue
  name=node.args[0].value.lstrip('-').replace('-','_')
  if 'token' in name or 'key' in name:continue
  for kw in node.keywords:
   if kw.arg=='default':
    try:args[name]=ast.literal_eval(kw.value)
    except ValueError:
     if isinstance(kw.value,ast.Call) and isinstance(kw.value.func,ast.Name) and kw.value.func.id in ('int','float'):
      args[name]={'int':int,'float':float}[kw.value.func.id](ast.literal_eval(kw.value.args[0]))
 d=YAML(typ='safe').load((src/'configs/dyn_config.yaml').read_text());d.update(YAML(typ='safe').load((src/'configs/protoss_5_vs_5.yaml').read_text())['intrinsic'])
 # The upstream 5v5 YAML omits this required field. Explicit compatibility
 # override borrowed from its protoss_10_vs_11 configuration, not a tuned score.
 d['reward_imagine_steps']=2
 args.update(N=5,obs_dim=92,state_dim=130,action_dim=11,device='cpu',batch_size=2,wandb=False,tb_plot=False,algorithm='R3DM')
 agent=R3DM_Agent(SimpleNamespace(**args),dot(d),{'obs_shape':92,'n_actions':11})
 b,t,n=2,7,5
 batch={'obs_n':torch.randn(b,t+1,n,92),'last_onehot_a_n':torch.nn.functional.one_hot(torch.randint(11,(b,t+1,n)),11).float(),'s':torch.randn(b,t+1,130),'r':torch.randn(b,t,1),'a_n':torch.randint(11,(b,t,n)),'active':torch.ones(b,t,1),'dw':torch.zeros(b,t,1),'avail_a_n':torch.ones(b,t+1,n,11)}
 class Replay:
  def sample(self,count):return copy.deepcopy(batch),t
 params=list(agent.eval_parameters)+list(agent.wm.parameters())
 before=fingerprint(params);metrics=agent.train(Replay(),100);after=fingerprint(params);assert before!=after
 return {'status':'cpu_algorithm_train_pass','metrics':{k:float(v) for k,v in metrics.items()},'before':before,'after':after,'scope':'official R3DM train step with world-model and QMIX updates; scheduled role update and environment runner not validated'}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('algorithm',choices=['r3dm','dmawm']);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);torch.manual_seed(13)
 result=globals()[a.algorithm]();result.update(algorithm=a.algorithm,synthetic_data=True,sc2_launched=False,gpu_used=False)
 save(a.output,result);print(json.dumps(result,indent=2))
