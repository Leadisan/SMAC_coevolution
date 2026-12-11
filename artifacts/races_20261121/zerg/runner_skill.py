"""One designated lure; healthy attackers keep original orders. Public opponent identity is scored, not assumed."""
from candidate import *
from coord import Policy as Camp
from grouping import Policy as Rear
MODES={'hook':(0,0,0),'hook2':(1,0,1),'arc':(2,0,1),'pivot':(2,1,1),'drawone':(0,1,2),'steady':(1,1,2)}
class Policy:
    needs_base=False
    def __init__(self,arm):
        self.method,self.low,self.rotate=MODES[arm];self.base=Camp('camp');self.coord=None;self.prev={};self.owners={};self.bait=None;self.age=0;self.moved=0;self.direction=None;self.last_hits={}
    def act(self,s,old):
        ans,mode=self.base.act(s,old);self.age+=1
        live={a:u for a,u in s['allies'].items() if u['alive']};foes=s['visible_enemies']
        if len(live)<2 or not foes:return ans,mode
        cen=center([xy(v) for v in live.values()]);kinds={a:typ(v) for a,v in live.items()}
        if self.coord is None:self.coord={a:xy(v) for a,v in live.items()}
        inferred={a:0 for a in live}
        for e,f in foes.items():
            q=xy(f);pos=self.prev.get(e)
            if self.owners.get(e) not in live:self.owners[e]=min(live,key=lambda a:dist(xy(live[a]),q))
            cand=[a for a,v in live.items() if v['health_lost_since_previous_decision']>0 and dist(xy(v),q)< (7 if typ(f)==HYDRA else 2.5)]
            if len(cand)==1:self.owners[e]=cand[0]
            elif pos and dist(pos,q)>.45:
                dx,dy=q[0]-pos[0],q[1]-pos[1];n=hypot(dx,dy)
                def score(a):
                    x=xy(live[a]);ex,ey=x[0]-pos[0],x[1]-pos[1];d=hypot(ex,ey)
                    return (dx*ex+dy*ey)/(n*max(d,.1))-.017*d+.13*(a==self.owners[e])
                self.owners[e]=max(live,key=score)
            inferred[self.owners[e]]+= 1 if typ(f)==LING else 1.8 if typ(f)==HYDRA else 2.8
            self.prev[e]=q
        def weight(a):
            u=live[a];hp=u['health']/u['max_health'];hits=u['health_lost_since_previous_decision']
            return inferred[a]+.75*(kinds[a]==LING)+1.2*(hp<.63)+.6*(hits>0) -4*(kinds[a]==BANE)
        selector=max(live,key=weight)
        if self.bait not in live or weight(selector)>weight(self.bait)+1.25:
            self.bait=selector;self.moved=0
        a=self.bait;u=live[a];pos=xy(u);r=s['relations'][a];baitkind=typ(u)
        chase=[e for e in foes if self.owners[e]==a]
        if not chase or baitkind==BANE:return ans,mode
        gap=min(r[e]['distance']-(5.7 if typ(foes[e])==HYDRA else 1.0) for e in chase)
        if inferred[a]<(2.1 if self.low else 1.3) and not(u['health_lost_since_previous_decision']>0 and u['health']<.55*u['max_health']):return ans,mode
        if gap>4.0:return ans,mode
        helpers=[v for b,v in live.items() if b!=a];med=center([xy(v) for v in helpers]);q=center([xy(foes[e]) for e in chase]);opts=dirs(s,a)
        if self.low and self.moved==0 and u['health']>u['max_health']*.73 and u['health_lost_since_previous_decision']==0:return ans,mode
        if self.method==1 and baitkind==HYDRA and u['weapon_cooldown_loops']<8 and any(r[e]['smac_attack_available'] and foes[e]['health']<=12.2 for e in foes):return ans,mode
        def quality(pt):
            margins=[dist(pt,xy(foes[e]))-(5.7 if typ(foes[e])==HYDRA else 1.0) for e in chase]
            wall=min(pt[0],32-pt[0],pt[1],32-pt[1]);dg=dist(pt,med)
            # Stay out of the crowded center, let other units shoot while turning around it.
            return .85*min(4,min(margins))+.15*sum(min(5,x) for x in margins)/len(margins)+.3*min(4,wall)-(.18 if self.rotate else .06)*max(0,dg-4)-.4*max(0,2-dg)
        choices=[(quality(pt)+.16*(self.direction==d),d) for d,pt in opts.items()]
        if choices and max(choices)[0]>=quality(pos)-(.18 if self.method==2 else .02):
            act=max(choices)[1];self.direction=act;ans[index(a)]=act;mode[a]='single_public_lure';self.moved+=1
        return ans,mode
