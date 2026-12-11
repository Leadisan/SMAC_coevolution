"""Type-supported contact selector and a ranged-vs-melee cooldown option."""
import math
from learned_contact import LearnedContact
from solo_skill import SoloSkill,opportunity
from run_solo import read,HERE


class ContactV2:
    def __init__(self,selection=None):
        self.mode=(selection or {}).get('*','v2')
        self.model=LearnedContact()
        self.identity=SoloSkill({'*':'baseline'})
        self.counts=read(HERE/'revision_protocol.json')['dev_pair_episode_counts']
        self.special=(read(HERE/'special_frozen.json')['chosen'] if self.mode=='v2' else self.mode)
        self.observation=None

    def act(self,payload,base_actions):
        state=payload['state']; context=opportunity(state)
        if context is None:
            self.observation=None; return base_actions
        actor,unit,target,foe=context
        pair=f"{unit['unit_type_id']}-{foe['unit_type_id']}"
        if pair=='74-73' and self.special not in ('baseline',None):
            actions=self.model.act(payload,base_actions)
            self.observation=self.model.observation
            self.observation['mode']=self.special
            cd=unit['weapon_cooldown_loops']; rel=state['relations'][actor][target]
            if cd<=state['step_mul'] or self.special=='shoot':return actions
            if self.special=='chase' or rel['distance']<=float(self.special.removeprefix('space')):
                choices=[]
                speed=state['unit_type_profiles']['74']['movement_speed_native']
                for key,move in state['movement_candidates'][actor].items():
                    origin=unit['position'];end=move['destination'];dx,dy=(b-a for a,b in zip(origin,end));length=math.hypot(dx,dy)
                    if length<=0:continue
                    step=min(length,speed*state['step_mul']/16)
                    remaining=math.dist([origin[0]+dx*step/length,origin[1]+dy*step/length],foe['position'])
                    if self.special=='chase' and remaining<rel['distance']-.05:
                        choices.append((remaining,int(key)))
                    if self.special!='chase' and rel['distance']+.05<remaining<=rel['smac_attack_distance_limit']:
                        choices.append((-remaining,int(key)))
                if choices:
                    self.observation['new']=actions[int(actor[1:])]=min(choices)[1]
                    self.observation['decision']='cooldown_move'
            return actions
        if self.mode=='v2' and self.counts.get(pair,0)>=3:
            actions=self.model.act(payload,base_actions);self.observation=self.model.observation
            return actions
        actions=self.identity.act(payload,base_actions);self.observation=self.identity.observation
        self.observation['decision']='delegate'
        return actions
