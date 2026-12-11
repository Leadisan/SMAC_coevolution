"""One injury-triggered support step during a gap in all explicit ground attack orders."""
from join_line import TeamPolicy as Baseline
from policy1 import endpoints, idx, damage, dist

class TeamPolicy:
    def __init__(self):
        self.base=Baseline();self.used=False
    def act(self,s,default):
        actions,mode=self.base.act(s,default)
        if self.used:return actions,mode
        guns={a:u for a,u in s["allies"].items() if u["alive"] and u["unit_type_id"]!=54}
        enemies={e:v for e,v in s["visible_enemies"].items() if v["unit_type_id"]!=54}
        if len(guns)<2 or not enemies:return actions,mode
        def relation(a,e):return s["relations"][a][e]
        if any(relation(a,e)["smac_attack_available"] for a in guns for e in enemies):return actions,mode
        opportunities=[]
        for patient,p in guns.items():
            if p["health_lost_since_previous_decision"]<=0 or p["health"]>.8*p["max_health"]:continue
            for e,v in enemies.items():
                if not relation(patient,e)["in_enemy_weapon_range"]:continue
                for helper,u in guns.items():
                    if helper==patient or u["health"]<.70*u["max_health"]:continue
                    if u["weapon_cooldown_loops"]<=8 and any(relation(helper,f)["in_weapon_range"] for f in enemies):continue
                    current=u["position"]; minimum=dist(current,v["position"])
                    if minimum>11:continue
                    dirs=dict(endpoints(s,helper))
                    if not dirs: continue
                    def score(q):
                        # Public command radius is six for ground soldiers. Excess retreat distance and crowding cost time.
                        to_command=max(0,dist(q,v["position"])-6)
                        crowd=sum(max(0,1.1-dist(q,w["position"])) for a,w in guns.items() if a!=helper)
                        return to_command+.4*crowd+.12*dist(q,p["position"])
                    old=actions[idx(helper)];old_pos=dirs.get(old,current)
                    best=min(dirs,key=lambda d:score(dirs[d]))
                    advantage=score(old_pos)-score(dirs[best])
                    if advantage<.3 or old==best:continue
                    priority=damage(v,p)/max(1,p["health"])+.15*advantage-.03*minimum
                    opportunities.append((-priority,helper,patient,e,best))
        if opportunities:
            _,helper,patient,e,move=min(opportunities)
            actions=actions.copy();actions[idx(helper)]=move;self.used=True
            mode=f"implicit_support_{helper}_{patient}_{e}"
        return actions,mode
