"""Assign a visible approach lane to the durable ranged unit during scattered SC2 encounters."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import giant,blend
def towards(s,a,p,away=False):
    u=s['allies'][a];cur=math.dist(u['position'],p)
    choices=[(math.dist(giant.predicted_move(s,a,j)['destination'],p),int(j)) for j in s['movement_candidates'][a]]
    if not choices:return 1
    d,j=(max if away else min)(choices);return j if (d>cur+.05 if away else d<cur-.05) else 1
class TeamPolicy:
    def __init__(self,variant):
        self.base=blend.TeamPolicy('blend');self.mode=variant;self.age=0;self.compact=None;self.telemetry={}
    def act(self,payload,base):
        s=payload['state'];self.age+=1;old=self.base.act(payload,base);out=old.copy();foes=s['visible_enemies']
        live={a:u for a,u in s['allies'].items() if u['alive']};gs=[a for a,v in live.items() if v['unit_type_id']==4]
        if self.compact is None:self.compact=max(math.dist(x['position'],y['position']) for x in live.values() for y in live.values())<=6
        if not gs or self.compact or len(live)<3:return old
        giants=[e for e,v in foes.items() if v['unit_type_id']==4]
        if self.mode=='opposite' and giants:
            for a in gs:
                u=live[a];rel=s['relations'][a]
                if u['weapon_cooldown_loops']>8:continue
                capable=[e for e in giants if rel[e]['smac_attack_available'] and rel[e]['in_weapon_range']]
                if not capable:continue
                old_target='e'+str(old[giant.idx(a)]-6)
                if old_target in foes and giant.hp(foes[old_target])<=22:continue
                if sum(live[b]['unit_type_id']!=73 and s['relations'][b][e]['in_weapon_range'] for b in live for e in capable)<2:continue
                out[giant.idx(a)]=giant.shot(min(capable,key=lambda e:giant.hp(foes[e])))
            return out
        if self.mode=='opposite' or self.age>24:return old
        g=min(gs,key=lambda a:sum(math.dist(live[a]['position'],v['position']) for v in live.values()))
        gun=live[g];p=gun['position']
        if giant.hp(gun)<.62*(gun['max_health']+gun['max_shield']):return old
        if not foes:return old
        e=min(giants or foes,key=lambda k:math.dist(p,foes[k]['position']));q=foes[e]['position']
        if math.dist(p,q)>14:return old
        crowded=any(s['relations'][a][e]['in_enemy_weapon_range'] for a in live if a!=g)
        if self.mode=='lead_guard' and not crowded:return old
        rel=s['relations'][g]
        if not any(r['in_weapon_range'] for r in rel.values()):
            out[giant.idx(g)]=towards(s,g,q)
        for a,u in live.items():
            if a==g:continue
            if any(r['smac_attack_available'] and r['in_weapon_range'] for r in s['relations'][a].values()) and u['weapon_cooldown_loops']<=8:continue
            if math.dist(u['position'],q)<math.dist(p,q)-.5 and math.dist(u['position'],p)>2:
                out[giant.idx(a)]=towards(s,a,p)
        self.telemetry={'base':old,'gun':g,'threat':e}
        return out
