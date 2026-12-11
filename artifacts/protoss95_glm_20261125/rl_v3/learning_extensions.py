"""Optional terminal shaping and leave-one-out opening baselines; defaults are no-ops."""
from collections import defaultdict
import numpy as np


def terminal_hp_ratios(native_env):
    """Training-only terminal aggregate. Never supplied to policy features or FM."""
    def ratio(units):
        maximum=sum(float(u.health_max)+float(u.shield_max) for u in units.values())
        hp=sum(max(0.,float(u.health))+max(0.,float(u.shield)) for u in units.values())
        return float(np.clip(hp/maximum,0,1)) if maximum else 0.
    return {'ally_hp_ratio':ratio(native_env.agents),'enemy_hp_ratio':ratio(native_env.enemies)}


def add_terminal_hp(rewards,terminated,metadata,coefficient):
    if not np.isfinite(coefficient) or coefficient<0:raise ValueError('terminal-hp-coef must be finite and nonnegative')
    result=np.array(rewards,copy=True)
    if coefficient==0 or not terminated[-1]:return result
    stats=metadata.get('terminal_hp')
    if not stats or any(k not in stats for k in ('ally_hp_ratio','enemy_hp_ratio')):
        raise ValueError('terminal HP aggregates missing; recollect, do not infer invisible enemies as dead')
    a,e=stats['ally_hp_ratio'],stats['enemy_hp_ratio']
    if not np.isfinite([a,e]).all() or not 0<=a<=1 or not 0<=e<=1:raise ValueError('invalid terminal ratios')
    result[-1]+=coefficient*np.clip(a-e,-1,1)
    return result


def blend_group_baseline(episodes,metadata,alpha=0.,gamma=1.):
    """Mix GAE with discounted (win - OTHER group members' win rate).

    Returns/critic targets are unchanged. Singletons and collector truncations
    remain plain GAE. All members use the same scenario AND native initial state,
    independent action RNG seeds, and identical behavior checkpoint.
    """
    if not 0<=alpha<=1 or not 0<=gamma<=1:raise ValueError('alpha/gamma outside [0,1]')
    if alpha==0:return 0
    groups=defaultdict(list)
    for i,(ep,m) in enumerate(zip(episodes,metadata)):
        if not ep['terminated'][-1]:continue
        if not m.get('scenario_sha256') or not m.get('initial_state_sha256'):raise ValueError('opening identities required for grouping')
        groups[(m['scenario_sha256'],m['initial_state_sha256'],m.get('sc2_seed'),m.get('model_sha256'))].append(i)
    count=0
    for ids in groups.values():
        if len(ids)<2:continue
        seeds=[metadata[i]['sample_seed'] for i in ids]
        if len(set(seeds))!=len(seeds):raise ValueError('group requires independent action sampling seeds')
        wins=np.asarray([metadata[i]['outcome']=='win' for i in ids],float)
        for k,i in enumerate(ids):
            ep=episodes[i];baseline=(wins.sum()-wins[k])/(len(ids)-1)
            relative=(wins[k]-baseline)*gamma**np.arange(len(ep['advantage'])-1,-1,-1)
            ep['advantage']=((1-alpha)*ep['advantage']+alpha*relative).astype(np.float32)
            count+=1
    return count
