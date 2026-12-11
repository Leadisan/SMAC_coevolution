"""Reassign one legal existing rifle shot when visible healing can offset the current split fire."""
from join_line import TeamPolicy as Earlier
from policy1 import idx, dist, damage, attack

class TeamPolicy:
    def __init__(self):
        self.base=Earlier();self.last={};self.age={};self.medical=None

    def act(self,s,default):
        actions,mode=self.base.act(s,default)
        own={a:u for a,u in s['allies'].items() if u['alive']}
        if self.medical is None:self.medical=any(u['unit_type_id']==54 for u in own.values())
        if not self.medical:return actions,mode
        foes={e:v for e,v in s['visible_enemies'].items() if v['unit_type_id']!=54}
        med=[v for v in s['visible_enemies'].values() if v['unit_type_id']==54]
        for e,v in foes.items():
            self.age[e]=0 if e in self.last and v['health']>self.last[e]+.3 else self.age.get(e,100)+1
        self.last={e:v['health'] for e,v in foes.items()}
        if len(foes)<2 or not med:return actions,mode
        guns={a:u for a,u in own.items() if u['unit_type_id']!=54 and actions[idx(a)]>=6 and 'e'+str(actions[idx(a)]-6) in foes}
        if len(guns)<2:return actions,mode
        assignment={a:'e'+str(actions[idx(a)]-6) for a in guns}
        if len(set(assignment.values()))==1:return actions,mode
        def heal(e):
            v=foes[e];near=any(dist(m['position'],v['position'])<4.8 for m in med)
            return (4.5 if self.age.get(e,100)<=3 else 2.6) if near else 0
        if not any(heal(e)>=4 for e in assignment.values()):return actions,mode
        def quality(targets):
            minimum=100;values=[]
            for e,v in foes.items():
                group=[a for a,h in targets.items() if h==e]
                if not group:continue
                burst=sum(damage(guns[a],v) for a in group if guns[a]['weapon_cooldown_loops']<=8)
                if burst>=v['health']+heal(e):duration=.7
                else:
                    dps=sum(damage(guns[a],v)*8/(14 if guns[a]['unit_type_id']==48 else 25) for a in group)
                    duration=1+max(0,v['health']-burst)/max(.22,dps-heal(e))
                minimum=min(minimum,duration);values.append(min(.5,1/max(1,duration)))
            return 1/max(.5,minimum)+.1*sum(values)
        old=quality(assignment);best=(old,None,None)
        for a,u in guns.items():
            e=assignment[a]
            if u['weapon_cooldown_loops']>7 or foes[e]['health']<=damage(u,foes[e]):continue
            for h in set(assignment.values()):
                if h==e or not s['relations'][a][h]['smac_attack_available']:continue
                alternative=assignment.copy();alternative[a]=h;v=quality(alternative)
                if v>best[0]+1e-9:best=(v,a,h)
        value,a,h=best
        if a and value>old*1.24+.012:
            actions[idx(a)]=attack(h);mode='contest_healed_target_'+a+'_'+h
        return actions,mode
