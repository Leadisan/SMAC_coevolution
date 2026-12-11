"""Keep the ranged SC2 game units within supporting reach of a live Colossus."""
import math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stance,giant
class TeamPolicy:
    def __init__(self,variant):
        self.base=giant.Incumbent();self.variant=variant;self.age=0;self.giant=None;self.last={};self.done=False;self.telemetry={}
    def act(self,payload,base_actions):
        self.age+=1;s=payload['state'];live={a:u for a,u in s['allies'].items() if u['alive']};foes=s['visible_enemies']
        before=self.base.act(payload,base_actions);out=stance.choose(s,before,'anchor',self.last)
        self.last={e:v['position'] for e,v in foes.items()}
        if self.age==1:
            if not any(v['unit_type_id']==4 for v in live.values()) or max(math.dist(v['position'],w['position']) for v in live.values() for w in live.values())<=6:
                self.done=True
        if self.done:return out
        giants=[a for a,v in live.items() if v['unit_type_id']==4]
        if not giants:self.done=True;return out
        if self.giant not in giants:
            self.giant=min(giants,key=lambda a:sum(math.dist(live[a]['position'],v['position']) for v in live.values()))
        g=live[self.giant];xy=g['position']
        common=[e for e in foes if s['relations'][self.giant][e]['in_weapon_range'] and
                sum(s['relations'][a][e]['smac_attack_available'] for a in live)>=2]
        if self.variant=='stage_battery' and (self.age>24 or (self.age>4 and common)):
            self.done=True;return out
        # Mobile gun escorts keep the first group of approaching enemies in reach of the game unit's fire.
        voters=[u['position'] for a,u in live.items() if a!=self.giant]
        if not voters:return out
        center=tuple(sum(q[k] for q in voters)/len(voters) for k in (0,1))
        def stride(a,point):
            u=live[a];moves=s['movement_candidates'][a]
            opts=[(math.dist(giant.predicted_move(s,a,j)['destination'],point),int(j)) for j in moves]
            return min(opts)[1] if opts and min(opts)[0]<math.dist(u['position'],point)-.05 else 1
        cluster=sum(math.dist(xy,q)<5.5 for q in voters)
        if not common and not any(r['in_weapon_range'] for r in s['relations'][self.giant].values()):
            if cluster<min(2,len(voters)):
                tgt=center if self.variant=='mobile_battery' else xy
                out[giant.idx(self.giant)]=stride(self.giant,tgt)
        for a,v in live.items():
            if a==self.giant:continue
            ownrel=s['relations'][a];src=v['position'];gap=math.dist(src,xy)
            physical=[e for e in foes if ownrel[e]['in_weapon_range']]
            if physical and v['weapon_cooldown_loops']<=8:
                legal=[e for e in physical if ownrel[e]['smac_attack_available']]
                if legal:
                    old='e'+str(out[giant.idx(a)]-6)
                    out[giant.idx(a)]=giant.shot(old if old in legal else min(legal,key=lambda e:giant.hp(foes[e])))
                elif v['unit_type_id']!=73:out[giant.idx(a)]=1
                continue
            limit=4.4 if v['unit_type_id']==73 else 5.5
            if gap>limit or (not common and gap>3.4 and self.age<15):out[giant.idx(a)]=stride(a,xy)
            elif not foes and self.age<=10:out[giant.idx(a)]=1
        self.telemetry={'base':before,'gun':self.giant,'ready_support':common}
        return out
