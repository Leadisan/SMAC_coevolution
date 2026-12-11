"""Use a game-trained pursuit classifier to gate Terran roles in joint combat."""
import json,math
from pathlib import Path
from track_features import PublicTracker
from policy1 import dist,towards,attack,damage,endpoints,center,idx,TeamPolicy as Basic
from policy2 import TeamPolicy as Mark
class TeamPolicy:
    def __init__(self):
        self.t=0;self.tracker=PublicTracker();self.weights=json.loads(Path(__file__).with_name('tracker_model.json').read_text())['weights']
        self.inner=None;self.variant='balanced';self.turns={}
    def act(self,s,base):
        self.t+=1
        live={a:u for a,u in s['allies'].items() if u['alive']};guns={a:u for a,u in live.items() if u['unit_type_id']!=54};foes={e:u for e,u in s['visible_enemies'].items() if u['unit_type_id']!=54}
        if self.inner is None:
            xy=[u['position'] for u in live.values()];self.spread=max(dist(a,b) for a in xy for b in xy)>6
            if self.spread:self.inner=Mark();self.inner.preset='mark'
            else:self.inner=Basic();self.inner.mode='dodge'
        out,_=self.inner.act(s,base)
        def compact(units):return {k:[u['unit_type_id'],u['position'],u['health']] for k,u in units.items()}
        fs=self.tracker.observe(compact(live),compact(foes))
        if not self.spread or not guns:return out,'compact'
        risk={a:{} for a in live}
        for e,features in fs.items():
            scores={a:sum(v*w for v,w in zip(x,self.weights)) for a,x in features.items()};mx=max(scores.values());scores={a:math.exp(v-mx) for a,v in scores.items()};total=sum(scores.values())
            for a,v in scores.items():risk[a][e]=v/total
        reach={a:[e for e in foes if s['relations'][a][e]['smac_attack_available']] for a in guns}
        for a,u in live.items():
            p=u['position']
            th={e:w for e,w in risk[a].items() if w>.15 and dist(p,foes[e]['position'])<10.5}
            incoming=sum(w for e,w in th.items())
            friends={b:v for b,v in guns.items() if b!=a}
            if incoming<(.75 if self.variant=='bait' else 1.35) or not friends:continue
            if u['unit_type_id']==54 and s['heal_candidates'].get(a) and max((v['health_lost_since_previous_decision'] for v in live.values()),default=0)>u['health_lost_since_previous_decision']:continue
            if a in guns and u['weapon_cooldown_loops']<=5 and any(foes[e]['health']<=damage(u,foes[e]) for e in reach[a]):continue
            # Predict the remaining incoming salvos along a cardinal route and
            # prefer leading the fixed enemy into friendly fire, using only
            # present legal positions. Avoid routes that finish at a blocked wall.
            grid={0:(0,0),2:(0,1),3:(0,-1),4:(1,0),5:(-1,0)}
            moves=[0]+[k for k,v in endpoints(s,a)]
            best=(-1e20,0)
            for move in moves:
                delta=grid[move];q=p;positions={e:v['position'] for e,v in foes.items() if e in th}
                val=0;cd=u['weapon_cooldown_loops']; health=u['health']
                for k in range(8):
                    q=[max(.8,min(31.2,q[j]+delta[j]*1.125)) for j in range(2)]
                    near=[];cost=0
                    for e,w in th.items():
                        foe=foes[e];r=6.96 if foe['unit_type_id']==51 else 5.8;pos=positions[e];gap=dist(q,pos)
                        if gap>r:
                            frac=min(1.15,gap-r+.15)/gap;pos=tuple(z+(y-z)*frac for z,y in zip(pos,q));positions[e]=pos
                        if dist(pos,q)<=r+.01:cost+=w*damage(foe,u)*(.37 if foe['unit_type_id']==51 else .67)
                        support=sum(damage(v,foe)*(.37 if v['unit_type_id']==51 else .67) for b,v in friends.items() if dist(v['position'],pos)<(6.85 if v['unit_type_id']==51 else 5.75)+.4*k)
                        near.append(support*w)
                    val-=cost*(1.12 if health>55 else 1.52)
                    val+=max(near,default=0)*.64
                    health-=cost
                    if move==0 and cd<=0 and a in guns and any(dist(q,v['position'])<=(6.9 if u['unit_type_id']==51 else 5.8) for v in foes.values()):
                        val+=max(damage(u,v) for v in foes.values());cd=24 if u['unit_type_id']==51 else 13
                    cd-=8
                val-=max(0,2.2-min(q[0],q[1],32-q[0],32-q[1]))*1.35
                if (val,-move)>best:best=(val,-move)
            m=-best[1]
            if m:out[idx(a)]=m
            elif a in guns and not reach[a] and any(s['relations'][a][e]['in_weapon_range'] for e in th):out[idx(a)]=1
        return out,'public_pursuit_'+self.variant
