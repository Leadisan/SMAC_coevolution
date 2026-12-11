"""Meet an exposed hydralisk on its actual route instead of leaving it fighting at the old muster."""
from candidate import *
from intercept import Policy as Incumbent
class Policy:
    needs_base=False
    def __init__(self,arm):self.policy=Incumbent('screen_snipe');self.arm=arm;self.age=0;self.spread=None;self.mark=None;self.helpers=[];self.left=0;self.cool=0;self.drift=None;self.last_seen={}
    def act(self,s,old):
        out,log=self.policy.act(s,old);self.age+=1;self.cool=max(0,self.cool-1)
        live={a:v for a,v in s['allies'].items() if v['alive']};opp=s['visible_enemies']
        if self.spread is None:self.spread=max(dist(xy(a),xy(b)) for a in live.values() for b in live.values())>6
        if not self.spread or not opp or len(live)<3 or self.age>35 or 'bane_screen' in log:return out,log
        rel=s['relations'];cent=center([xy(v) for v in live.values()])
        def near(a):
            return min(opp,key=lambda e:rel[a][e]['distance']-(5 if typ(opp[e])==HYDRA else .8))
        def helpers(a,e):
            return sorted((b for b in live if b!=a and typ(live[b])!=BANE),key=lambda b:(max(0,rel[b][e]['distance']-(5.5 if typ(live[b])==HYDRA else 1.3))/(1.15 if typ(live[b])==HYDRA else 1.47),dist(xy(live[b]),xy(live[a]))))
        def cover(a,e):return sum(rel[b][e]['in_weapon_range'] is True for b in live if b!=a)
        if self.mark not in live or self.left<=0:
            if self.cool:return out,log
            candidates=[]
            for a,u in live.items():
                if typ(u)!=HYDRA:continue
                e=near(a);k=typ(opp[e]);margin=rel[a][e]['distance']-(5.85 if k==HYDRA else 1.0)
                buddies=helpers(a,e)
                if len(buddies)<2 or margin>2.8 or cover(a,e)>0:continue
                closest=min(dist(xy(live[b]),xy(u)) for b in buddies)
                if closest<3.4 and u['health_lost_since_previous_decision']<2:continue
                candidates.append((closest-1.8*margin+.025*(90-u['health']),a,e,buddies[:2]))
            if not candidates:return out,log
            _,self.mark,e,self.helpers=max(candidates);self.left=12;self.cool=16
            a=self.mark;u=live[a];pts=[xy(live[b]) for b in self.helpers];mid=center([xy(u),xy(u),*pts]);self.drift=vector(mid,xy(opp[e]),-1.5)
        a=self.mark;u=live[a];e=near(a);f=opp[e];friends=[b for b in self.helpers if b in live]
        if not friends or cover(a,e)>=2:
            self.left=0;return out,log
        self.left-=1;commands=[]
        for b in friends:
            v=live[b];p=xy(v);r=rel[b];j=index(b)
            if r[e]['smac_attack_available']:new=attack(e)
            elif typ(v)==HYDRA and r[e]['in_weapon_range'] is True:new=1
            elif any(rr['smac_attack_available'] and opp[ff]['health']<=12 for ff,rr in r.items()):continue
            else:
                chase=xy(f)
                q=vector(self.drift,chase, min(3.1,dist(chase,self.drift))) if self.arm!='rescue_push' else vector(xy(u),chase,min(1.8,dist(chase,xy(u))))
                new=toward(s,b,q)
            if out[j]!=new:commands.append([b,out[j],new]);out[j]=new
        if self.arm!='rescue_push':
            j=index(a);r=rel[a];physical=[e for e in opp if r[e]['in_weapon_range'] is True];ready=u['weapon_cooldown_loops']<=6
            finish=any(opp[e]['health']<12.2 for e in physical)
            if not(finish and ready) and (not ready or self.arm=='rescue_early' or not physical or u['health']<45):
                pos=xy(u);goal=self.drift;opts=dirs(s,a)
                def value(p):
                    clearance=min(dist(p,xy(g))-(5.8 if typ(g)==HYDRA else 1.1) for g in opp.values())
                    return -.88*dist(p,goal)+.55*min(2,clearance)
                best=max(((value(p),k) for k,p in opts.items()),default=None)
                if best and best[0]>value(pos)+.10 and out[j]!=best[1]:commands.append([a,out[j],best[1]]);out[j]=best[1]
        if commands:log['rescue']=[a,friends,e,commands]
        return out,log
