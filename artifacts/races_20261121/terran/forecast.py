"""Short-horizon public pursuit model; output a legal cardinal move or a fire command."""
import math
from policy1 import TeamPolicy as Basic,idx,attack,damage,dist,endpoints,center,towards
VECT={2:(0,1),3:(0,-1),4:(1,0),5:(-1,0)}
def move_toward(pos,dest,step):
    gap=dist(pos,dest);scale=min(1,step/max(.01,gap))
    return (pos[0]+(dest[0]-pos[0])*scale,pos[1]+(dest[1]-pos[1])*scale)
def clamp(p):return max(1,min(31,p))
class TeamPolicy(Basic):
    def __init__(self):
        super().__init__();self.mode='dodge';self.guess={};self.hist={};self.starts={};self.style='forecast'
    def act(self,s,old):
        out,_=super().act(s,old)
        live={a:u for a,u in s['allies'].items() if u['alive']};fighters={a:u for a,u in live.items() if u['unit_type_id']!=54}
        foes={e:u for e,u in s['visible_enemies'].items() if u['unit_type_id']!=54}
        if not fighters:return out,'no_ground'
        if not self.starts:self.starts={a:u['position'] for a,u in live.items()}
        if self.diameter<=6 and self.style!='combined':return out,'compact_dodge'
        for e,v in foes.items():
            prev=self.hist.get(e)
            if self.guess.get(e) not in live: 
                group=[a for a,u in live.items() if v['unit_type_id']==48 or u['unit_type_id']!=54] or list(live)
                self.guess[e]=min(group,key=lambda a:dist(v['position'],live[a]['position']))
            if prev is not None:
                dx=v['position'][0]-prev[0];dy=v['position'][1]-prev[1];n=math.hypot(dx,dy)
                if n>.45:
                    def likelihood(a):
                        u=live[a];gap=dist(prev,u['position'])
                        cos=((u['position'][0]-prev[0])*dx+(u['position'][1]-prev[1])*dy)/max(0.1,n*gap)
                        return cos-.008*gap+.065*(self.guess[e]==a)
                    candidates=[a for a,u in live.items() if v['unit_type_id']==48 or u['unit_type_id']!=54]
                    self.guess[e]=max(candidates,key=likelihood)
        self.hist={e:u['position'] for e,u in foes.items()}
        legal={a:[e for e in foes if s['relations'][a][e]['smac_attack_available']] for a in fighters}
        totals={e:sum(damage(u,foes[e]) for a,u in fighters.items() if e in legal[a]) for e in foes}
        chosen={}
        for a,u in fighters.items():
            if legal[a]: 
                t=min(legal[a],key=lambda e:(foes[e]['health']/max(1,totals[e]),s['relations'][a][e]['distance'],e));out[idx(a)]=attack(t);chosen[a]=t
            elif foes:
                t=min(foes,key=lambda e:s['relations'][a][e]['distance']-.85*sum(e in l for l in legal.values()));out[idx(a)]=towards(s,a,foes[t]['position'])
            else:
                planet=center(list(fighters.values()));out[idx(a)]=towards(s,a,planet) if dist(u['position'],planet)>2 else 1
        for a,u in live.items():
            enemies=[e for e in foes if self.guess[e]==a and s['relations'][a][e]['distance']<12]
            allies=[(b,v) for b,v in fighters.items() if b!=a]
            if not enemies or not allies:continue
            own_range={48:5.75,51:6.9,54:0}[u['unit_type_id']]
            share=len(enemies); near=min(s['relations'][a][e]['distance'] for e in enemies)
            if near>10.5:continue
            origin=u['position'];options=[(0,None)]+[(j,p) for j,p in endpoints(s,a)]
            def payoff(action,endpoint):
                pos=origin; np={e:foes[e]['position'] for e in enemies}; avail_cd=u['weapon_cooldown_loops']; score=0
                for h in range(1,10):
                    if action:
                        vx,vy=VECT[action]; speed=1.12 if u['unit_type_id']!=54 else 1.25
                        q=(clamp(pos[0]+vx*speed),clamp(pos[1]+vy*speed))
                        if q==pos:score-=1
                        pos=q
                    nearby=[]
                    for e in enemies:
                        v=foes[e]; r=6.9 if v['unit_type_id']==51 else 5.75
                        gap=dist(np[e],pos)
                        if gap>r:
                            np[e]=move_toward(np[e],pos,min(1.12,gap-r+.14))
                        if dist(np[e],pos)<=r+.01:
                            score-=(damage(v,u) if u['unit_type_id']!=54 or v['unit_type_id']==48 else 0)*(0.42 if v['unit_type_id']==51 else .70) * (1.45 if u['health']<35 else 1)
                        hits=0
                        for b,vb in allies:
                            R=6.88 if vb['unit_type_id']==51 else 5.75
                            if dist(vb['position'],np[e])<=R+.27*h:
                                hits+=damage(vb,v)*(.39 if vb['unit_type_id']==51 else .66)
                        nearby.append(hits)
                    score+=max(nearby,default=0)*(.8 if self.style=='trap' else .46)
                    if action==0 and u['unit_type_id']!=54 and avail_cd<=0 and any(dist(pos,np[e])<=own_range for e in enemies):
                        score+=max(damage(u,foes[e]) for e in enemies)*.94
                        avail_cd=24 if u['unit_type_id']==51 else 13
                    avail_cd=max(0,avail_cd-8)
                if action:
                    score-=1.25
                    score-=max(0,3-min(pos[0],pos[1],32-pos[0],32-pos[1]))*1.4
                return score
            scores=[(payoff(k,p),-k,k) for k,p in options]
            k=max(scores)[2]
            if k and a in chosen and u['weapon_cooldown_loops']<=3 and damage(u,foes[chosen[a]])>=foes[chosen[a]]['health']: k=0
            if k:out[idx(a)]=k
            elif a not in chosen and u['unit_type_id']!=54 and any(s['relations'][a][e]['in_weapon_range'] for e in enemies):out[idx(a)]=1
        return out,self.style
