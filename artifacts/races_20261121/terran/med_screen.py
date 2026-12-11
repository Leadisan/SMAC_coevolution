"""Test whether a healthy Medivac can briefly take a Marine's first attention while retaining healing reach."""
from champ import TeamPolicy as Frozen
from policy1 import dist,endpoints,idx
class TeamPolicy:
    def __init__(self):
        self.old=Frozen()
        self.steps={}
    def act(self,s,base):
        acts,phase=self.old.act(s,base)
        own={a:u for a,u in s['allies'].items() if u['alive']}
        guns={a:u for a,u in own.items() if u['unit_type_id']!=54};med={a:u for a,u in own.items() if u['unit_type_id']==54}
        enemy={e:u for e,u in s['visible_enemies'].items() if u['unit_type_id']==48}
        if not guns or not enemy:return acts,phase
        for a,u in med.items():
            i=idx(a)
            if acts[i]>=6 or u['health']<u['max_health']*.7 or self.steps.get(a,0)>=5:continue
            candidates=[]
            for e,v in enemy.items():
                source=v['position'];med_gap=dist(u['position'],source)
                if not 4.7<=med_gap<=9.1:continue
                allies=sorted((dist(x['position'],source),b) for b,x in guns.items())
                gd,b=allies[0];g=guns[b]
                if not (gd<=8.4 and med_gap<=gd+2.0 and dist(u['position'],g['position'])<4.5):continue
                if not any(z['health']>.6*z['max_health'] for z in guns.values()):continue
                for k,q in [(1,u['position']),*endpoints(s,a)]:
                    gap=dist(q,source)
                    if gap>=gd-.15 or dist(q,g['position'])>4.3:continue
                    attackers=sum((dist(q,x['position'])<6.0) for x in enemy.values())
                    if attackers>2:continue
                    # Prefer the narrow region still able to return to the patient.
                    candidates.append((-.8*abs(gap-(gd-.55))-.15*dist(q,g['position'])-.15*attackers,k))
            if candidates:
                acts[i]=max(candidates)[1];self.steps[a]=self.steps.get(a,0)+1;phase='medical_screen'
        return acts,phase
