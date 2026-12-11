"""Hold one public pursuit assignment across several game decisions and draw those opponents through friendly range."""
import json,math
from pathlib import Path
from champ import TeamPolicy as Champion
from track_features import PublicTracker
from policy1 import idx,dist,endpoints,attack,damage
class TeamPolicy:
    def __init__(self):
        self.base=Champion();self.track=PublicTracker();self.w=json.loads((Path(__file__).resolve().parents[2]/'races_20261121/terran/tracker_model.json').read_text())['weights']
        self.slot=None;self.ttl=0;self.variant='pair'
    def act(self,s,default):
        actions,phase=self.base.act(s,default)
        live={k:v for k,v in s['allies'].items() if v['alive']};f={e:v for e,v in s['visible_enemies'].items() if v['unit_type_id']!=54};g={a:v for a,v in live.items() if v['unit_type_id']!=54}
        compact=lambda d:{k:[v['unit_type_id'],v['position'],v['health']] for k,v in d.items()}
        feat=self.track.observe(compact(live),compact(f))
        if not f or len(g)<2:return actions,phase
        risk={a:{} for a in g}
        for e,fe in feat.items():
            score={a:sum(v*w for v,w in zip(x,self.w)) for a,x in fe.items()};top=max(score.values());prob={a:math.exp(v-top) for a,v in score.items()};z=sum(prob.values())
            for a,v in prob.items():
                if a in g and s['relations'][a][e]['distance']<10:risk[a][e]=v/z
        threshold=1.35 if self.variant=='pair' else .88
        if self.slot not in g or self.ttl<=0 or sum(risk[self.slot].values())<.42:
            self.slot=max(g,key=lambda a:sum(risk[a].values())+.19*(g[a]['health_lost_since_previous_decision']>0))
            if sum(risk[self.slot].values())<threshold:self.slot=None;return actions,phase
            self.ttl=11
        a=self.slot;self.ttl-=1;u=g[a];p=u['position'];friends={b:v for b,v in g.items() if b!=a}
        pursuers={e:f[e] for e,w in risk[a].items() if w>.28}
        if not pursuers:return actions,phase
        if any(s['relations'][a][e]['smac_attack_available'] and f[e]['health']<=damage(u,f[e]) and u['weapon_cooldown_loops']<=5 for e in f):return actions,phase
        med=[v for v in live.values() if v['unit_type_id']==54]
        def rating(q):
            delta=[q[j]-p[j] for j in range(2)]
            future=[max(.8,min(31.2,p[j]+6*delta[j])) for j in range(2)]
            security=[];cover=[]
            for e,v in pursuers.items():
                ep=v['position'];r=(5 if v['unit_type_id']==48 else 6)+u['radius']+v['radius']
                gap=dist(future,ep);move=min(5.5,max(0,gap-r));end=[x+(y-x)*move/max(.1,gap) for x,y in zip(ep,future)]
                security.append(min(6,gap-r));cover.append(sum(max(0,1-max(0,dist(z['position'],end)-(5 if z['unit_type_id']==48 else 6)-z['radius']-v['radius'])/4) for z in friends.values()))
            wall=max(0,3-min(future[0],future[1],32-future[0],32-future[1]))
            heal=min((max(0,dist(future,z['position'])-5) for z in med),default=0)
            return min(security)+1.5*sum(cover)/len(cover)-.22*wall-.08*heal
        opts=[(1,p),*endpoints(s,a)];best=max(opts,key=lambda row:rating(row[1]))
        if best[0]!=1 and rating(best[1])>rating(p)+.25:
            actions[idx(a)]=best[0];phase='lure_'+a
        for b,z in friends.items():
            if sum(risk[b].values())>.65:continue
            legal=[e for e in pursuers if s['relations'][b][e]['smac_attack_available']]
            if legal:
                e=min(legal,key=lambda e:f[e]['health']/max(1,sum(damage(v,f[e]) for c,v in friends.items() if s['relations'][c][e]['in_weapon_range'])))
                actions[idx(b)]=attack(e);continue
            if z['weapon_cooldown_loops']<=8 and any(s['relations'][b][e]['in_weapon_range'] for e in pursuers):actions[idx(b)]=1
        return actions,phase
