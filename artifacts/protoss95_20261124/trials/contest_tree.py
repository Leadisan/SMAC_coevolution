"""Choose one complete skill at the first disagreement using all competing current orders."""
from collections import Counter
import math
from decision import HERE,child,read,slim,opening
from dispatch import gap,MOVE
KINDS=(73,74,4)
def names():
    return ['shot_history_safe','forward_model','giant_cover_switch','screen_orbit']
def features(us,vs,orders,step):
    f=opening(us,vs);f['step']=step
    f['real_hp_margin']=sum(v[2]+v[3] for v in us.values())-sum(v[2]+v[3] for v in vs.values())
    f['fraction_shields']=sum(v[3] for v in us.values())/max(1,sum(v[2]+v[3] for v in us.values()))
    ranged=[v for v in us.values() if v[0]!=73]
    f['shooters_ready']=sum(v[4]<=8 for v in ranged)
    worst=sorted(us,key=lambda a:sum(gap(v,us[a])<=.5 for v in vs.values()),reverse=True)
    front=us[worst[0]];f['front_kind']=front[0];f['front_shield']=front[3];f['front_threats']=sum(gap(v,front)<=.5 for v in vs.values())
    rating=[]
    for e,v in vs.items():
        n=sum(gap(u,v)<=.25 and u[4]<=8 for u in us.values());danger=sum(gap(v,u)<=.25 for u in us.values())
        rating.append((n,danger,(v[2]+v[3])/18))
    f['can_concentrate']=max((a for a,b,z in rating),default=0)
    f['enemy_with_2_shooters']=sum(a>=2 for a,b,z in rating)
    f['killable']=sum(a>=z and a>0 for a,b,z in rating)
    f['split_form']=f['diameter']*f['stalkers']
    f['support_shortfall']=f['front_threats']-f['can_concentrate']
    for a,order in orders.items():
        col=lambda k:a+'_'+k
        f[col('new')]=sum(x!=y for x,y in zip(order,orders[next(iter(orders))]))
        focus=Counter(k for k in order if k>=6)
        f[col('focus')]=max(focus.values(),default=0)
        readyshots=moving=0;estimated=0.;at_risk=0.;reservation=Counter()
        for i,cmd in enumerate(order):
            k='u'+str(i)
            if k not in us:continue
            u=us[k]
            if cmd>=6 and (v:=vs.get('e'+str(cmd-6))) is not None:
                margin=gap(u,v)
                if margin<=.1 and u[4]<=8:
                    readyshots+=1;power=(16 if u[0]==73 else (13 if v[0]==73 else 18) if u[0]==74 else (30 if v[0]==73 else 20))
                    reservation[cmd]+=power
            if cmd in MOVE:
                moving+=1
                if u[4]<=8 and any(gap(u,v)<=.1 for v in vs.values()):at_risk+=1
        estimated=sum(min(z,vs['e'+str(key-6)][2]+vs['e'+str(key-6)][3]) for key,z in reservation.items())
        f[col('ready')]=readyshots;f[col('movement')]=moving;f[col('skipped_ready')]=at_risk;f[col('volley')]=estimated
    return f
def choose(tree,f):
    while 'key' in tree:tree=tree['left'] if f[tree['key']]<=tree['cut'] else tree['right']
    return tree['arm']
class TeamPolicy:
    def __init__(self,variant):
        model=read(HERE/'models'/(variant+'.json'));self.names=model['arms'];self.tree=model['tree']
        self.team={a:child(a) for a in self.names};self.selected=None;self.step=0;self.telemetry={}
    def act(self,payload,base):
        self.step+=1
        if self.selected:return self.team[self.selected].act(payload,base)
        orders={a:c.act(payload,base.copy()) for a,c in self.team.items()}
        if len(set(map(tuple,orders.values())))==1:return next(iter(orders.values()))
        s=payload['state'];f=features(slim(s['allies']),slim(s['visible_enemies']),orders,self.step)
        self.selected=choose(self.tree,f);self.telemetry={'selected':self.selected,'step':self.step};return orders[self.selected]
