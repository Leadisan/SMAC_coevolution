"""Apply one support movement to the grounded victim at the first publicly verifiable warning."""
import math
import json
from join_line import TeamPolicy as Deployed
from policy1 import endpoints

def assess(gun, point, enemies):
    radius={48:.375, 51:.5625}
    ranges={48:5., 51:6.}
    depths=[ranges[v['unit_type_id']]+radius[v['unit_type_id']]+radius[gun['unit_type_id']]-math.dist(point,v['position']) for v in enemies.values()]
    return sum(d>=0 for d in depths), round(sum(max(0,d) for d in depths),6)

class TeamPolicy:
    def __init__(self):
        self.base=Deployed()
        self.prev=set()
        self.size=None
        self.consumed=False

    def act(self,state,orders):
        actions,mode=self.base.act(state,orders)
        if self.consumed:
            return actions,mode
        own={a:u for a,u in state['allies'].items() if u['alive'] and u['unit_type_id']!=54}
        foes={e:v for e,v in state['visible_enemies'].items() if v['alive'] and v['unit_type_id']!=54}
        if self.size is None:
            self.size=len(own)
        relations=state['relations']
        warnings={}
        for a in own:
            threats=[e for e in foes if relations[a][e]['in_enemy_weapon_range']]
            if len(threats)>=2 and not any(other!=a and ou['weapon_cooldown_loops']<=8 and any(relations[other][e]['in_weapon_range'] and relations[other][e]['smac_attack_available'] for e in threats) for other,ou in own.items()):
                warnings[a]=threats
        eligible=sorted(self.prev.intersection(warnings),key=lambda a:int(a[1:]))
        self.prev=set(warnings)
        if len(own)!=self.size or len(foes)!=self.size or not eligible:
            return actions,mode
        self.consumed=True
        a=eligible[0];u=own[a];j=int(a[1:]);p=u['position']
        peers=sorted((round(math.dist(p,v['position']),6),int(b[1:]),b) for b,v in own.items() if b!=a)
        snapshot={'actor':a,'threats':warnings[a],'base':actions[j],'status':'no_improvement','peers':None}
        if peers:
            original_d,_,b=peers[0];peer=own[b]['position'];r=assess(u,p,foes)
            opts=[]
            for k,q in endpoints(state,a):
                gap=round(math.dist(q,peer),6);risk=assess(u,q,foes)
                if gap < original_d and risk < r:
                    opts.append((risk,gap,k))
            snapshot.update(peers=b,risk_before=r,peer_distance_before=original_d)
            if opts:
                risk,gap,k=min(opts)
                snapshot.update(move=k,risk_after=risk,peer_distance_after=gap,status='same' if k==actions[j] else 'changed')
                actions[j]=k
        return actions,str(mode)+'|early_support='+json.dumps(snapshot,sort_keys=True,separators=(',',':'))
