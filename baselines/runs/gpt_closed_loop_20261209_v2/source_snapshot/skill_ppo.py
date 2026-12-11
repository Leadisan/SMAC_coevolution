"""Minimal recurrent skill-conditioned PPO, with a training-only state critic.

This is NOT the official MAPPO baseline. Options share a learned policy with
one-hot skill conditioning; the archive records evaluated latent skills, not
human-authored control code. Full episodes are replayed for recurrent PPO.
"""
import copy,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from common import digest,file_hash,save

torch.set_num_threads(1)
class SkillPolicy(nn.Module):
 def __init__(self,obs_dim,state_dim,n_agents=5,n_actions=11,nskills=3,hidden=64):
  super().__init__(); self.config=dict(obs_dim=obs_dim,state_dim=state_dim,n_agents=n_agents,n_actions=n_actions,nskills=nskills,hidden=hidden)
  self.fc=nn.Linear(obs_dim+n_agents+nskills,hidden); self.gru=nn.GRUCell(hidden,hidden); self.head=nn.Linear(hidden,n_actions)
  self.critic=nn.Sequential(nn.Linear(state_dim+nskills,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh(),nn.Linear(128,1))
  nn.init.orthogonal_(self.head.weight,gain=.01); nn.init.zeros_(self.head.bias)
 def initial_hidden(self): return torch.zeros(self.config['n_agents'],self.config['hidden'])
 def forward(self,obs,z,h,avail):
  n=self.config['n_agents']; zt=torch.nn.functional.one_hot(torch.as_tensor(z),self.config['nskills']).float()
  x=torch.cat([obs,torch.eye(n),zt.expand(n,-1)],-1)
  h=self.gru(torch.tanh(self.fc(x)),h); logits=self.head(h).masked_fill(~avail.bool(),-1e9)
  if not avail.bool().any(-1).all(): raise ValueError('empty legal action mask')
  return Categorical(logits=logits),h
 def value(self,state,z):
  zt=torch.nn.functional.one_hot(torch.as_tensor(z),self.config['nskills']).float()
  return self.critic(torch.cat([state,zt],-1)).squeeze(-1)
 def fingerprint(self):
  h=hashlib.sha256()
  for name,tensor in self.state_dict().items(): h.update(name.encode());h.update(tensor.detach().numpy().tobytes())
  return h.hexdigest()

def public_features(env,obs):
 # Own unit health and positions are public. Enemy visibility is read ONLY from
 # actual masked per-agent observations; env.enemies is never used for routing.
 health=[u.health/u.health_max if u.health_max else 0 for _,u in sorted(env.agents.items())]
 offset=env.get_obs_move_feats_size(); ne,nf=env.get_obs_enemy_feats_size()
 seen=set()
 for row in obs:
  e=np.asarray(row[offset:offset+ne*nf]).reshape(ne,nf)
  seen.update(np.flatnonzero(np.any(e!=0,axis=1)).tolist())
 return {'mean_health':float(np.mean(health)),'living':int(sum(h>0 for h in health)),'visible_enemies':len(seen)}

def route(plan,features):
 r=plan['routing']
 if features['mean_health']<r['low_health_threshold']: return r['low_health_skill']
 if features['visible_enemies']>0: return r['enemy_visible_skill']
 return r['default_skill']

def play(env,model,plan,rng,training=False,fixed_skill=None):
 env.reset(); start=time.monotonic(); h=model.initial_hidden(); records=[]; descriptors=[]; options=[]; switches=0; z=None; remaining=0
 weights=np.array([s['training_weight'] for s in sorted(plan['skills'],key=lambda s:s['skill_id'])]); weights/=weights.sum()
 before=public_features(env,env.get_obs()); last_health=before['mean_health']; done=False
 while not done:
  obs=np.asarray(env.get_obs(),dtype=np.float32); state=np.asarray(env.get_state(),dtype=np.float32); avail=np.asarray(env.get_avail_actions(),dtype=bool)
  feat=public_features(env,obs)
  if remaining<=0:
   new_z=int(fixed_skill) if fixed_skill is not None else (int(rng.choice(3,p=weights)) if training else route(plan,feat))
   switches+=int(z is not None and new_z!=z); z=new_z; remaining=plan['routing']['option_horizon']
   option={'skill_id':z,'start_step':len(records),'start':feat,'native_return':0.,'actions':[]}
  with torch.no_grad():
   dist,h=model(torch.from_numpy(obs),z,h,torch.from_numpy(avail)); value=model.value(torch.from_numpy(state),z)
   action=dist.sample() if training else dist.probs.argmax(-1); logp=dist.log_prob(action)
  if not all(avail[i,a] for i,a in enumerate(action.tolist())): raise RuntimeError('illegal action')
  restarts=env.force_restarts; raw_reward,done,info=env.step(action.tolist())
  if env.force_restarts!=restarts: raise RuntimeError('transport restart: not a valid loss')
  next_feat=public_features(env,env.get_obs()); survival=next_feat['mean_health']-last_health; last_health=next_feat['mean_health']
  skill=next(s for s in plan['skills'] if s['skill_id']==z)
  # Shared native reward is always present; extra damage term excludes terminal.
  shaped=raw_reward/20. + (0 if done else skill['damage_weight']*raw_reward/20.)+skill['survival_weight']*survival
  alive=~avail[:,0]
  records.append(dict(obs=obs,state=state,avail=avail,action=action.numpy(),old_logp=logp.numpy(),value=float(value),reward=shaped,native_reward=float(raw_reward),skill=z,alive=alive))
  descriptors.append({'skill':z,'public':feat,'attacks':int(((action.numpy()>=6)&alive).sum()),'moves':int((((action.numpy()>=2)&(action.numpy()<6))&alive).sum()),'alive':int(alive.sum())})
  option['native_return']+=float(raw_reward);option['actions'].append(action.tolist())
  remaining-=1
  if remaining==0 or done:
   option.update(end_step=len(records),end=next_feat,termination='episode_terminal' if done else 'horizon');options.append(option)
  if len(records)>env.episode_limit+1: raise RuntimeError('environment failed to terminate')
 truncated=bool(info.get('episode_limit',False)); bootstrap=0.
 if truncated:
  # Continuing value at time limit, with the policy's next option convention.
  next_z=z if remaining>0 or fixed_skill is not None else (int(rng.choice(3,p=weights)) if training else route(plan,next_feat))
  with torch.no_grad(): bootstrap=float(model.value(torch.tensor(np.asarray(env.get_state()),dtype=torch.float32),next_z))
 result={'case_id':env.audit['case_id'],'initial_state_hash':env.audit['initial_state_hash'],'seed':env.audit['case']['seed'],
 'outcome':bool(info.get('battle_won',False)),'steps':len(records),'truncated':truncated,'bootstrap':bootstrap,'seconds':time.monotonic()-start,
 'native_return':sum(r['native_reward'] for r in records),'shaped_return':sum(r['reward'] for r in records),'switches':switches,'descriptor':descriptors,'options':options}
 return records,result

def gae(records,bootstrap,gamma=.99,lam=.95):
 adv=np.zeros(len(records),np.float32); nxt=bootstrap; carry=0.
 for i in reversed(range(len(records))):
  r=records[i]; carry=r['reward']+gamma*nxt-r['value']+gamma*lam*carry; adv[i]=carry; nxt=r['value']
 return adv,adv+np.array([r['value'] for r in records],np.float32)

def update(model,optimizer,episodes,plan,epochs=3):
 before=model.fingerprint(); seq=[]
 for records,result in episodes:
  a,ret=gae(records,result['bootstrap']); seq.append((records,a,ret))
 alladv=np.concatenate([x[1] for x in seq]); mean,std=alladv.mean(),alladv.std()+1e-8
 metrics=[]
 for epoch in range(epochs):
  optimizer.zero_grad(); total=0.; err=0.; entropies=[]; allratios=[]
  for records,adv,ret in seq:
   h=model.initial_hidden(); losses=[]
   for i,r in enumerate(records):
    dist,h=model(torch.from_numpy(r['obs']),r['skill'],h,torch.from_numpy(r['avail']))
    logp=dist.log_prob(torch.from_numpy(r['action'])); old=torch.from_numpy(r['old_logp']); mask=torch.from_numpy(r['alive']).float(); denom=mask.sum().clamp_min(1)
    if epoch==0: err=max(err,float((logp.detach()-old).abs().max()))
    ratio=(logp-old).exp(); an=float((adv[i]-mean)/std); pg=-torch.minimum(ratio*an,ratio.clamp(.8,1.2)*an)
    entropy=(dist.entropy()*mask).sum()/denom
    val=model.value(torch.from_numpy(r['state']),r['skill'])
    ec=next(s['entropy_coef'] for s in plan['skills'] if s['skill_id']==r['skill'])
    losses.append((pg*mask).sum()/denom+.5*(val-float(ret[i]))**2-ec*entropy)
    entropies.append(float(entropy.detach())); allratios.extend(ratio.detach()[mask.bool()].tolist())
   total=total+torch.stack(losses).mean()/len(seq)
  if epoch==0 and err>1e-5: raise RuntimeError('on-policy recurrent replay mismatch: '+str(err))
  if not torch.isfinite(total): raise RuntimeError('nonfinite PPO loss')
  total.backward(); norm=nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=True); optimizer.step()
  metrics.append({'loss':float(total.detach()),'gradient_norm':float(norm),'entropy':float(np.mean(entropies)),'clip_fraction':float(np.mean(np.abs(np.array(allratios)-1)>.2)),'replay_error':err})
 after=model.fingerprint()
 if before==after: raise RuntimeError('no parameter update')
 return {'before':before,'after':after,'epochs':metrics}

def train(env,model,plan,steps,out,seed=101):
 out=Path(out); out.mkdir(parents=True,exist_ok=False); torch.manual_seed(seed); rng=np.random.default_rng(seed)
 optimizer=torch.optim.Adam(model.parameters(),lr=3e-4); completed=0; batch=0; log=[]
 while completed<steps:
  episodes=[]
  for _ in range(4):
   ep=play(env,model,plan,rng,training=True); episodes.append(ep); completed+=len(ep[0])
  metrics=update(model,optimizer,episodes,plan); metrics.update(env_steps=completed,batch=batch)
  # Save actual on-policy transitions, not just action prose or summary counts.
  arrays={}
  for j,(records,res) in enumerate(episodes):
   for key in ('obs','state','avail','action','old_logp','value','reward','skill','alive'):
    arrays[f'ep{j}_{key}']=np.asarray([r[key] for r in records])
   save(out/f'b{batch:04d}_ep{j}.json',res)
  np.savez_compressed(out/f'b{batch:04d}.npz',**arrays); log.append(metrics)
  print(json.dumps({'phase':'train','batch':batch,'steps':completed,'wins':sum(e[1]['outcome'] for e in episodes),'loss':metrics['epochs'][-1]['loss']}),flush=True); batch+=1
 checkpoint=out/'policy.pt'; torch.save({'config':model.config,'state_dict':model.state_dict(),'optimizer':optimizer.state_dict()},checkpoint)
 from skill_archive import executable_plan
 result={'steps':completed,'requested_steps':steps,'overshoot':'complete four-episode batch','updates':len(log),'checkpoint':str(checkpoint),'sha256':file_hash(checkpoint),'parameter_hash':model.fingerprint(),'training':log,'guidance_consumed':executable_plan(plan),'guidance_hash':digest(executable_plan(plan))}
 save(out/'training.json',result); return result

def evaluate(env,model,plan,count,out,fixed_skill=None):
 out=Path(out); out.mkdir(parents=True,exist_ok=False); rows=[]; rng=np.random.default_rng(0)
 for i in range(count):
  _,r=play(env,model,plan,rng,fixed_skill=fixed_skill); rows.append(r); save(out/f'episode_{i:04d}.json',r)
  print(json.dumps({'phase':'evaluation','episode':i,'win':r['outcome'],'steps':r['steps']}),flush=True)
 result={'episodes':rows,'wins':sum(r['outcome'] for r in rows),'games':len(rows),'win_rate':sum(r['outcome'] for r in rows)/len(rows),'policy_hash':model.fingerprint(),'plan_hash':digest(plan)}
 save(out/'evaluation.json',result); return result

def capability_card(evaluations,plan):
 cards=[]
 for z,ev in enumerate(evaluations):
  d=[x for r in ev['episodes'] for x in r['descriptor']]; alive=sum(x['alive'] for x in d)
  cards.append({'skill_id':z,'hypothesis':next(s['description'] for s in plan['skills'] if s['skill_id']==z),'games':ev['games'],'wins':ev['wins'],'win_rate':ev['win_rate'],
   'attack_action_fraction':sum(x['attacks'] for x in d)/max(1,alive),'move_action_fraction':sum(x['moves'] for x in d)/max(1,alive),
   'mean_native_return':float(np.mean([r['native_return'] for r in ev['episodes']])),
   'observed_failures':sum(not r['outcome'] for r in ev['episodes']),'limitations':'Whole-game latent skill evaluation; not yet proof of reusable local option or generalization.'})
 return {'source':'independent development rollouts','skills':cards,'quality_metric':'complete game wins','test_data_used':False}

def load(path):
 d=torch.load(path,map_location='cpu',weights_only=False); m=SkillPolicy(**d['config']);m.load_state_dict(d['state_dict']);return m
