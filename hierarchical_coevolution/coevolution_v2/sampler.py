"""Extend frozen sampler without changing historical code or results."""
import copy,math
import numpy as np
from hierarchical_coevolution.lower_learning.sampler import Sampler as Base
from hierarchical_coevolution.lower_learning.contract import hp


def features(payload,option):
    s=payload['state'];u=s['allies'][option['protected']];e=s['visible_enemies'].get(option['target'])
    return [hp(u),sum(v['alive'] for v in s['allies'].values()),len(s['visible_enemies']),
            math.dist(u['position'],e['position']) if e else 0.,option['elapsed']/8]


def local_label(before,after,option):
    """Observable local predicate only: never use battle win or invisible-enemy death."""
    u=after['state']['allies'][option['protected']];e=after['state']['visible_enemies'].get(option['target'])
    if not u['alive']:return 'abort'
    if e is None:return 'unknown'
    b=before['state'];eb=b['visible_enemies'].get(option['target'])
    if eb is None:return 'unknown'
    gain=math.dist(u['position'],e['position'])-math.dist(b['allies'][option['protected']]['position'],eb['position'])
    if gain>=1 and hp(u)>=hp(b['allies'][option['protected']])-.1:return 'complete'
    return 'continue'


class Sampler(Base):
    def __init__(self,*args,**kwargs):super().__init__(*args,**kwargs);self.boundaries=[];self.invocation_start=None
    def step(self,policy,deterministic=False,rollout_cut=False):
        if policy and (self.env is None or self.option is None):policy.reset()
        row,t=super().step(policy,deterministic,rollout_cut)
        if t:
            t['hidden_before']=policy.hidden_before.tolist()
            t['obs'],t['critic_obs']=[x.tolist() for x in policy.augment(np.array(t['obs'],np.float32),np.array(t['critic_obs'],np.float32))]
            _,nc=policy.augment(np.zeros((5,124),np.float32),np.array(t['next_critic_obs'],np.float32));t['next_critic_obs']=nc.tolist()
            if t['option_before']['elapsed']==0:self.invocation_start=copy.deepcopy(t['before_payload'])
            label=local_label(self.invocation_start,t['after_payload'],t['option_before'])
            record={'episode_id':t['episode_id'],'option_id':t['option_id'],'features':features(t['after_payload'],dict(t['option_before'],elapsed=t['option_before']['elapsed']+1)),
                    'label':label,'end_reason':t['option_end_reason'],'source':'observable_local_predicate_v1','env_step':t['env_step']}
            self.boundaries.append(record);self.emit('local_boundary_label',**record)
            if t['option_end_reason']:
                self.emit('initiation_label',episode_id=t['episode_id'],features=features(self.invocation_start,dict(t['option_before'],elapsed=0)),label=label if label in ('complete','abort') else 'unknown')
        return row,t
