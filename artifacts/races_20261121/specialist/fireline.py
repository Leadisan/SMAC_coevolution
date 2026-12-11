"""Help ranged units reach free firing positions around visible game targets."""
from pathlib import Path
import math,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import giant
def sep(x,y):return math.dist(x,y)
class TeamPolicy:
    def __init__(self,variant):
        self.base=giant.Incumbent();self.variant=variant;self.telemetry={}
    def act(self,payload,base_actions):
        s=payload['state'];foes=s['visible_enemies']
        orig=self.base.act(payload,base_actions);out=orig.copy()
        alive={a:u for a,u in s['allies'].items() if u['alive']}
        if len(alive)<2 or not foes:return orig
        if self.variant=='ranged_line' and sum(u['unit_type_id']==74 for u in alive.values())<2:return orig
        if self.variant=='giant_line' and not any(u['unit_type_id']==4 for u in alive.values()):return orig
        planned={};marked={}
        ready={}
        for a,u in alive.items():
            ready[a]=[e for e in foes if s['relations'][a][e]['smac_attack_available'] and s['relations'][a][e]['in_weapon_range']]
        for a,u in sorted(alive.items(),key=lambda item:(not bool(ready[item[0]]),item[0])):
            i=giant.idx(a);src=u['position'];kind=u['unit_type_id'];cd=u['weapon_cooldown_loops']
            if ready[a] and cd<=8:
                if orig[i]<6:
                    e=min(ready[a],key=lambda e:(giant.hp(foes[e]),s['relations'][a][e]['distance']))
                    out[i]=giant.shot(e)
                planned[a]=src;continue
            if kind==73 or ready[a]:
                planned[a]=src;continue
            native=[e for e in foes if s['relations'][a][e]['in_weapon_range']]
            if native and cd<=8:
                out[i]=1;planned[a]=src;continue
            def priority(e):
                support=sum(e in opp for opp in ready.values())
                return s['relations'][a][e]['distance']-.6*support-.007*(350-giant.hp(foes[e]))
            e=min(foes,key=priority);target=foes[e]['position']
            moves={int(k):giant.predicted_move(s,a,k)['destination'] for k in s['movement_candidates'][a]}
            if not moves:continue
            if self.variant=='contact_line' and orig[i] not in moves:continue
            def clearance(pos):
                # Blocking is measured on the next step and the step after it.
                # Nearby friends still following their original order are conservatively
                # represented at their public location until a new destination is committed.
                dx=target[0]-pos[0];dy=target[1]-pos[1];norm=max(1.e-4,math.hypot(dx,dy))
                ahead=[pos[0]+dx/norm*1.0,pos[1]+dy/norm*1.0]
                c=0.
                for b,v in alive.items():
                    if b==a:continue
                    friend=planned.get(b,v['position']);dist=sep(pos,friend);old=sep(src,v['position'])
                    rad=u['radius']+v['radius']
                    if dist<rad+.2 and dist<old+.05:c+=4.*(rad+.2-dist)
                    if sep(ahead,friend)<rad+.25:c+=1.7*(rad+.25-sep(ahead,friend))
                return c
            old=orig[i];best_move=old if old in moves else None
            if self.variant!='giant_line' and best_move is None and min((sep(src,v['position']) for b,v in alive.items() if a!=b),default=10)>2.3:continue
            score=lambda k:(sep(moves[k],target)+clearance(moves[k]),k!=old)
            best=min(moves,key=score)
            if not best_move or score(best)[0]+.12<score(best_move)[0]:
                out[i]=best;marked[a]=best
            planned[a]=moves.get(out[i],src)
        self.telemetry={'base':orig,'detours':marked}
        return out
