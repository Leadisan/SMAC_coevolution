"""G-6 public-only packing, per-controller cooldown belief, and stateless C ABI."""
import ctypes as ct
from copy import deepcopy
import math
from pathlib import Path
import numpy as np

ROOT = Path('/home/ubuntu/yunpan/RSI-STAR')
HERE = Path(__file__).resolve().parent
# (kind, radius, speed/game-loop, native range, period, max HP, max shields)
STATS = {
 73:(1,.5,2.25/16,.10009765625,19.2,100,50), 74:(2,.625,2.953125/16,6,29.92,80,80), 4:(3,1,2.25/16,7,24,200,150),
 48:(1,.375,2.25/16,5,13.7734375,45,0), 51:(2,.5625,2.25/16,6,24,125,0), 54:(3,.75,2.5/16,4,1,150,0),
 105:(1,.375,2.953125/16,.10009765625,11.13671875,35,0), 107:(2,.625,2.25/16,5,13.19921875,90,0), 9:(3,.375,2.5/16,.25,1,30,0)}
RACES = {'protoss':(73,74,4),'terran':(48,51,54),'zerg':(105,107,9)}


def legal_mask(state):
    mask=np.zeros((5,11),bool)
    for i in range(5):
        k=f'u{i}'; u=state['allies'].get(k,{})
        if not u.get('alive',False): mask[i,0]=True; continue
        mask[i,1]=True
        for a in state['movement_candidates'].get(k,{}):
            if int(a) not in (2,3,4,5):raise ValueError('invalid native movement ID')
            mask[i,int(a)]=True
        if u['unit_type_id']==54:
            for a in state.get('heal_candidates',{}).get(k,{}): mask[i,int(a)]=True
        else:
            for e in state['visible_enemies']:
                if state['relations'][k][e]['smac_attack_available']: mask[i,6+int(e[1:])]=True
    return mask


def validate_actions(actions,legal):
    a=np.asarray(actions)
    if a.shape!=(5,) or a.dtype.kind not in 'iu' or (a<0).any() or (a>10).any():
        raise ValueError('five integer action IDs required')
    if not np.asarray(legal)[np.arange(5),a].all(): raise ValueError('illegal action proposal')
    return a.astype(np.int32)


class CooldownEstimator:
    """Net damage is ambiguous: one belief sample plus an explicit default sample.

    No hidden enemy cooldown/order/target is consulted. Healing can hide a shot;
    mixed attackers cannot be uniquely identified. Estimates are not labels.
    """
    def __init__(self): self.reset()
    def reset(self): self.previous=None; self.cooldowns={}; self.follow={}; self.last_step=None
    def update(self,state):
        step=state.get('game_loop',8*(200-state.get('steps_remaining',200)))
        if self.last_step is not None and step<self.last_step: self.reset()
        if self.last_step==step and self.previous is not None:
            return self.samples(state)
        dt=8 if self.last_step is None else max(0,step-self.last_step)
        live={k:u for k,u in state['allies'].items() if u['alive']}
        foes=state['visible_enemies']
        remaining={k:max(0.,self.previous['allies'].get(k,{}).get('total',u['health']+u.get('shield',0))-u['health']-u.get('shield',0)) for k,u in live.items()} if self.previous else {}
        for e,v in foes.items():
            stats=STATS[v['unit_type_id']]; old=(self.previous or {}).get('enemies',{}).get(e)
            self.cooldowns[e]=max(0.,self.cooldowns.get(e,0.)-dt) if old else 0.
            eligible=[]
            for k,u in live.items():
                distance=math.dist(v['position'],u['position'])
                limit=stats[3]+stats[1]+STATS[u['unit_type_id']][1]+stats[2]*dt
                if v['unit_type_id']!=54 and distance<=limit: eligible.append(k)
            hit=[k for k in eligible if remaining.get(k,0)>.25]
            if hit:
                k=max(hit,key=lambda k:remaining[k]/max(.5,math.dist(v['position'],live[k]['position'])))
                self.cooldowns[e]=max(0.,stats[4]-dt*.5)
                # Do not attribute the same complete net loss to every enemy.
                remaining[k]=max(0.,remaining[k]-({73:16,74:18,4:20,48:6,51:10,105:5,107:12,9:35}.get(v['unit_type_id'],0)))
                self.follow[e]=k
            elif live:
                def cost(k):
                    d=math.dist(v['position'],live[k]['position']); direction=0.
                    if old:
                        delta=np.subtract(v['position'],old['position']); toward=np.subtract(live[k]['position'],old['position'])
                        denom=np.linalg.norm(delta)*np.linalg.norm(toward)
                        if denom>1e-8: direction=float(delta@toward)/denom
                    return d-3*direction-.3*(self.follow.get(e)==k)
                self.follow[e]=min(live,key=cost)
        self.cooldowns={e:self.cooldowns[e] for e in foes}
        self.follow={e:k for e,k in self.follow.items() if e in foes and k in live}
        self.previous={'allies':{k:{'total':u['health']+u.get('shield',0)} for k,u in live.items()},
                       'enemies':{e:{'position':list(v['position'])} for e,v in foes.items()}}
        self.last_step=step
        return self.samples(state)
    def samples(self,state):
        cds=np.zeros((2,5),np.float64); follows=np.full(5,-1,np.int32)
        for e,v in state['visible_enemies'].items():
            j=int(e[1:]); cds[0,j]=self.cooldowns.get(e,0.); cds[1,j]=STATS[v['unit_type_id']][4]*.55
            if e in self.follow: follows[j]=int(self.follow[e][1:])
        return cds,follows


class Params(ct.Structure):
    _fields_=[(k,ct.c_int) for k in ('length','passes','beam','joint')]+[(k,ct.c_double) for k in
        ('threshold','hp_weight','change_cost','tie_penalty','heal_per_loop','regen_per_loop','beam_half_length','beam_half_width')]
    def __init__(self,**kwargs):
        defaults=dict(length=64,passes=2,beam=3,joint=1,threshold=0.,hp_weight=1.,change_cost=0.,tie_penalty=400.,
                      heal_per_loop=4.5/8,regen_per_loop=.068/4,beam_half_length=1.45,beam_half_width=.8)
        if kwargs.keys()-defaults.keys(): raise ValueError('unknown FM parameters')
        defaults.update(kwargs);super().__init__(**defaults)


def pack(state,race):
    raw=np.zeros((10,8),np.float64)
    for side,units in ((0,state['allies']),(5,state['visible_enemies'])):
        for key,u in units.items():
            if not u.get('alive',True): continue
            uid=u['unit_type_id']
            if uid not in RACES[race]: raise ValueError('wrong race')
            i=side+int(key[1:]); cd=u.get('weapon_cooldown_loops') if side==0 else None
            raw[i]=[*u['position'],u['health'],u.get('shield',0.),0. if cd is None else cd,
                    u.get('energy',0.) if side==0 else 50. if uid==54 else 0.,STATS[uid][0],0.]
    return raw


class ForwardModel:
    def __init__(self,race,**params):
        self.race=race; self.params=Params(**params); self.estimator=CooldownEstimator()
        path=HERE/'combat_v4.so' if race=='protoss' else ROOT/f'artifacts/tz90_20261129/{race}/{race}_fm_v2.so'
        suffix='protoss_v4' if race=='protoss' else race+'_v2'
        self.lib=ct.CDLL(str(path))
        self.select=getattr(self.lib,'select_'+suffix); self.project=getattr(self.lib,'project_'+suffix)
        d=ct.POINTER(ct.c_double); i=ct.POINTER(ct.c_int)
        self.select.argtypes=[d,i,i,ct.c_int,d,d,i,ct.POINTER(Params),i,d];self.select.restype=ct.c_int
        self.project.argtypes=[d,i,i,ct.POINTER(Params),d];self.project.restype=ct.c_int
    def reset(self): self.estimator.reset()
    @staticmethod
    def pointer(array):
        return array.ctypes.data_as(ct.POINTER(ct.c_double if array.dtype==np.float64 else ct.c_int))
    def choose(self,state,proposals,priors=None):
        legal=legal_mask(state); seeds=np.ascontiguousarray([validate_actions(a,legal) for a in proposals],np.int32)
        if not 1<=len(seeds)<=8: raise ValueError('1..8 proposals required')
        prior=np.zeros(len(seeds),np.float64) if priors is None else np.ascontiguousarray(priors,np.float64)
        if prior.shape!=(len(seeds),) or not np.isfinite(prior).all(): raise ValueError('invalid priors')
        cd,follow=self.estimator.update(state); raw=pack(state,self.race)
        out=np.zeros(5,np.int32);scores=np.zeros(len(seeds)+2,np.float64)
        status=self.select(self.pointer(raw),self.pointer(legal.astype(np.int32)),self.pointer(seeds),len(seeds),self.pointer(prior),
                           self.pointer(cd),self.pointer(follow),ct.byref(self.params),self.pointer(out),self.pointer(scores))
        if status: raise ValueError(f'forward model rejected input: {status}')
        validate_actions(out,legal)
        return out.tolist(),dict(seed_scores=scores[:-2].tolist(),gain=float(scores[-2]),score=float(scores[-1]),
                                cooldown_samples=cd.tolist(),estimated_targets=follow.tolist())
    def simulate(self,raw,actions,follow=None):
        raw=np.ascontiguousarray(raw,np.float64);a=np.ascontiguousarray(actions,np.int32)
        if raw.shape!=(10,8) or a.shape!=(5,): raise ValueError('bad board/plan shape')
        f=np.full(5,-1,np.int32) if follow is None else np.ascontiguousarray(follow,np.int32)
        if f.shape!=(5,):raise ValueError('bad follows')
        out=np.zeros_like(raw)
        status=self.project(self.pointer(raw),self.pointer(a),self.pointer(f),ct.byref(self.params),self.pointer(out))
        if status:raise ValueError(f'project rejected input: {status}')
        return out
