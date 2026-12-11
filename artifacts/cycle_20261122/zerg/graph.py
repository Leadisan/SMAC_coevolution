from candidate import *
from cycle_policy import SPEED,RADIUS,DAMAGE
from forecast import Policy as Forecast
from aggro import Tracker
from value import predict
from pathlib import Path
import json
LEGACY=Path(__file__).resolve().parents[2]/'races_20261121/zerg'
CONFIG={'graph_lock':(1.1,2,0),'graph_pairs':(.75,2,1),'graph_swarm':(.75,3,1),'graph_free':(1.2,3,2),'graph_zerg':(.9,3,3),'graph_long':(.7,2,4)}
def toward_cont(p,q,s):return vector(p,q,min(s,dist(p,q)))
class GraphPolicy:
    needs_base=False
    def __init__(self,name):
        self.cfg=CONFIG[name];self.base=Forecast('forecast');self.hist=Tracker();self.est=json.loads((LEGACY/'aggro_model.json').read_text())['trees'];self.age=0;self.route={};self.last=None;self.pending=0
    def act(self,s,unused):
        out,log=self.base.act(s,None);self.age+=1
        al={a:v for a,v in s['allies'].items() if v['alive']};en=s['visible_enemies'];r=s['relations'];pr={}
        sa={a:[typ(v),xy(v),v['health'],v['weapon_cooldown_loops'],v['max_health']] for a,v in al.items()};se={e:[typ(v),xy(v),v['health'],None] for e,v in en.items()}
        for e in en:
            vals={a:predict(self.hist.vector(e,self.age,a,sa,se),self.est) for a in al};m=max(vals,key=vals.get)
            if vals[m]>=.32:pr[e]=(m,vals[m])
            for a,p in vals.items():self.hist.score[a,e]=p
        self.hist.after(sa,se)
        if len(al)<2 or not pr:return out,log
        gate,nh,mode=self.cfg
        candidates=[]
        for a,u in al.items():
            if typ(u)==BANE:continue
            ch=[e for e,(owner,v) in pr.items() if owner==a and r[a][e]['distance']<RADIUS[typ(en[e])]+5.]
            if not ch:continue
            pressure=sum(DAMAGE[typ(en[f])]*pr[f][1]*max(.35,1-max(0,r[a][f]['distance']-RADIUS[typ(en[f])])/6.5) for f in ch)
            helps=[b for b in al if b!=a and any(max(0,r[b][f]['distance']-RADIUS[typ(al[b])])/SPEED[typ(al[b])]<5 for f in ch)]
            if not helps:continue
            cost=DAMAGE[typ(u)]*(1 if any(v['in_weapon_range'] is True for v in r[a].values()) else .45)
            score=pressure/max(3,cost)+.70*(u['health']<u['max_health']*.45)+.2*(a==self.last)
            if mode==3 and typ(u)==HYDRA and u['weapon_cooldown_loops']<=8 and len(ch)<2:continue
            if score>gate:candidates.append((score,a,ch,helps))
        if not candidates:return out,log
        score,a,ch,helps=max(candidates);self.last=a;u=al[a];p=xy(u)
        e=min(ch,key=lambda f:en[f]['health']/18+.55*min(r[b][f]['distance']-RADIUS[typ(al[b])] for b in helps)+.50*r[a][f]['distance']-1.0*(typ(en[f])==BANE))
        # Prefer teammates outside the quarry's attack graph; they intercept its projected path.
        def help_order(b):
            eta=max(0,r[b][e]['distance']-RADIUS[typ(al[b])])/SPEED[typ(al[b])]
            return eta+.85*sum(owner==b for owner,c in pr.values())-1.2*(typ(al[b])==HYDRA and typ(en[e])==BANE)
        hs=sorted(helps,key=help_order)[:nh];H=6 if mode==4 else 4
        def plan(act,q):
            positions={f:xy(en[f]) for f in ch};helpers={b:xy(al[b]) for b in hs};z=p.copy();grade=0;vel=[q[k]-p[k] for k in (0,1)]
            for step in range(H):
                z=[max(.8,min(31.2,z[k]+vel[k])) for k in (0,1)]
                for f in ch:
                    fp=positions[f];k=typ(en[f]);D=dist(fp,z);positions[f]=toward_cont(fp,z,SPEED[k]) if D>RADIUS[k] else fp
                    grade-=pr[f][1]*DAMAGE[k]*max(0,min(1,1.25-(dist(z,positions[f])-RADIUS[k])*.68))
                target=positions[e]
                for b in hs:
                    v=al[b];k=typ(v);hp=helpers[b]
                    if dist(hp,target)>RADIUS[k]:hp=toward_cont(hp,target,SPEED[k])
                    helpers[b]=hp
                    d=dist(hp,target);grade+=.65*DAMAGE[k]*max(0,min(1,1.1-(d-RADIUS[k])*.45))
                grade+=min(min(z[0],z[1],32-z[0],32-z[1]),3)*.20
                if min(dist(z,q) for q in helpers.values())<1.1:grade-=2.5
                if act==1 and any(r[a][f]['in_weapon_range'] is True for f in ch):grade+=.7*DAMAGE[typ(u)]
            return grade,positions[e]
        curr,_=plan(1,p);choices=[(*plan(j,q),j) for j,q in dirs(s,a).items()]
        if not choices:return out,log
        value,target,act=max(choices)
        if value<curr+(2.3 if mode==1 else 4.):return out,log
        if u['weapon_cooldown_loops']<=7 and any(x['smac_attack_available'] and en[g]['health']<=DAMAGE[typ(u)] for g,x in r[a].items()):return out,log
        out[index(a)]=act
        for b in hs:
            v=al[b];k=typ(v);i=index(b)
            if r[b][e]['smac_attack_available']:new=attack(e)
            elif k==HYDRA and r[b][e]['in_weapon_range'] is True:new=1
            elif mode!=0 and out[i]>=6 and en.get('e'+str(out[i]-6),{}).get('health',999)<=DAMAGE[k]:continue
            else:new=toward(s,b,target)
            out[i]=new
        log['chase_intercept']=[a,ch,e,hs,round(value-curr,2)];return out,log
