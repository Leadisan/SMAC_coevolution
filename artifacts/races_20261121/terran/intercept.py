"""Send the currently supporting rifle toward an estimated future interception point."""
from salvo import TeamPolicy as Combat
from policy1 import dist,idx,attack,damage,towards,endpoints
from track_features import PublicTracker
from planner import step
import math
class TeamPolicy:
    def __init__(self):
        self.inner=Combat();self.tracker=PublicTracker();self.w=self.inner.inner.original.weights;self.variant='intercept';self.age=0
    def act(self,s,base):
        self.age+=1;out,mode=self.inner.act(s,base)
        live={a:u for a,u in s['allies'].items() if u['alive']};g={a:u for a,u in live.items() if u['unit_type_id']!=54};foes={e:u for e,u in s['visible_enemies'].items() if u['unit_type_id']!=54}
        compact=lambda x:{k:[v['unit_type_id'],v['position'],v['health']] for k,v in x.items()}
        feature=self.tracker.observe(compact(live),compact(foes))
        if not self.inner.inner.original.spread or len(g)<2 or not foes:return out,mode
        reach={a:[e for e in foes if s['relations'][a][e]['smac_attack_available']] for a in g}
        future={}; risk={a:0 for a in g}; marks={}
        for e,items in feature.items():
            scores={a:sum(v*w for v,w in zip(k,self.w)) for a,k in items.items()}; mx=max(scores.values());sco={a:math.exp(v-mx) for a,v in scores.items()};z=sum(sco.values())
            owner=max(sco,key=sco.get);marks[e]=owner;u=live[owner];p=u['position'];act=out[idx(owner)]
            for a,w in sco.items():
                if a in g and s['relations'][a][e]['distance']<9:risk[a]+=w/z
            if act in (2,3,4,5):
                vec={2:(0,1),3:(0,-1),4:(1,0),5:(-1,0)}[act];p=[max(1,min(31,p[i]+3.4*vec[i])) for i in range(2)]
            enemy=foes[e];ep=enemy['position'];er=(5 if enemy['unit_type_id']==48 else 6)+u['radius']+enemy['radius']
            future[e]=step(ep,p,min(3.35,max(0,dist(ep,p)-er)))
        for a,u in g.items():
            if not future or risk[a]>.65 or reach[a]:continue
            p=u['position'];near_guard=any(s['relations'][a][e]['in_weapon_range'] for e in foes)
            if near_guard and u['weapon_cooldown_loops']<=4:continue
            options=[(1,p),*endpoints(s,a)]
            def score(q):
                vals=[]
                for e,pt in future.items():
                    R=5 if u['unit_type_id']==48 else 6
                    wait=max(0,dist(q,pt)-R)
                    support=sum(1 for b,v in g.items() if b!=a and dist(v['position'],pt)<(5 if v['unit_type_id']==48 else 6)+2)
                    vals.append(-wait+.72*min(2,support)-.009*foes[e]['health']+(.65 if marks[e]!=a else 0))
                return max(vals)
            best=max(options,key=lambda row:(score(row[1]),row[0]==out[idx(a)]))
            if score(best[1])>score(p)+.15:out[idx(a)]=best[0];mode='intercept_'+a
        return out,mode
