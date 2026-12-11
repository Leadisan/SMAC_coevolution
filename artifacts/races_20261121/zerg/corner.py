"""Spatially separate incoming waves and stage different Zerg unit types around public rendezvous."""
from candidate import *
from grouping import Policy as Group
CONFIG={
 'retreat':(0,0,0,0), 'spread':(1,1,0,0), 'funnel':(1,2,0,0), 'moving':(1,1,1,0),'snare':(1,1,1,1),
 'tip':(0,1,0,1),'farwall':(1,0,0,1),'orbit':(1,2,2,0),
}
class Policy:
    needs_base=False
    def __init__(self,arm):
        self.cfg=CONFIG[arm];self.base=Group('ring');self.anchor_set=False;self.slots={};self.focus='';self.velocity={}
    def bind(self,s,live,foes):
        ps=[xy(u) for u in live.values()];origin=center(ps);vs=[xy(u) for u in foes.values()]
        dia=max(dist(x,y) for x in ps for y in ps)
        corners=([3,3],[3,29],[29,3],[29,29])
        if self.cfg[0] and vs:
            def cost(p):return (sum(dist(p,x) for x in ps)/len(ps)+.7*max(dist(x,p) for x in ps)
                                  -.65*sum(dist(p,x) for x in vs)/len(vs)-.20*min(dist(p,x) for x in vs))
        else:
            def cost(p):return sum(dist(p,x) for x in ps)
        anchor=min(corners,key=cost);self.base.anchor=anchor;self.base.spread=dia>7
        orientation=vector(anchor,origin,1);dx,dy=orientation[0]-anchor[0],orientation[1]-anchor[1]
        if abs(dx)+abs(dy)<.01:dx,dy=1,0
        lateral=sorted(live,key=lambda a: -xy(live[a])[0]*dy+xy(live[a])[1]*dx)
        for i,a in enumerate(lateral):
            kind=typ(live[a]);shift=(i-2)*(1.35 if self.cfg[1]!=2 else 2.);front=1.8 if kind in (LING,BANE) else -.35
            self.slots[a]=[max(1.5,min(30.5,anchor[0]+front*dx-shift*dy)),max(1.5,min(30.5,anchor[1]+front*dy+shift*dx))]
        self.anchor_set=True
    def act(self,s,old):
        live={a:u for a,u in s['allies'].items() if u['alive']};foes=s['visible_enemies']
        if not live:return [0]*5,{}
        if not self.anchor_set:self.bind(s,live,foes)
        out,mode=self.base.act(s,old)
        for a,u in live.items():
            pos=xy(u);kind=typ(u);r=s['relations'][a];cd=u['weapon_cooldown_loops'];i=index(a)
            slot=self.slots[a] if self.cfg[1] else self.base.anchor
            approaching=self.base.phase=='gather' and dist(pos,slot)>1.4
            if approaching and mode[a] in ('gather','rendezvous'):
                out[i]=toward(s,a,slot);mode[a]='stage_slot'
            if self.cfg[2] and approaching and out[i]>=6 and kind!=BANE:
                target='e'+str(out[i]-6)
                if sum(s['relations'][b][target]['smac_attack_available'] for b in live)<(3 if self.cfg[2]==2 else 2):
                    out[i]=toward(s,a,slot);mode[a]='delay_until_cover'
            if self.cfg[3] and kind!=BANE and foresafe(s,a,foes):
                ep=min((e for e in foes if typ(foes[e])==BANE),key=lambda e:r[e]['distance'])
                buddies=sum(dist(xy(v),pos)<3.2 for b,v in live.items() if b!=a)
                total=sum(12 for b in live if typ(live[b])==HYDRA and s['relations'][b][ep]['smac_attack_available'] and live[b]['weapon_cooldown_loops']<=8)
                if kind==HYDRA and r[ep]['smac_attack_available'] and r[ep]['distance']>2.8 and total>=foes[ep]['health']-.01:
                    out[i]=attack(ep);mode[a]='burst_intercept'
                elif buddies and (kind==LING or r[ep]['distance']<3.6):
                    near=xy(foes[ep]);others=[xy(v) for b,v in live.items() if b!=a]
                    def merit(q):return dist(q,near)+.35*min(dist(q,v) for v in others)-.05*dist(q,slot)
                    opts=[(merit(q),k) for k,q in dirs(s,a).items()]
                    if opts and max(opts)[0]>merit(pos)+.12:out[i]=max(opts)[1];mode[a]='scatter'
        return out,mode
def foresafe(s,a,foes):
    return any(typ(v)==BANE and s['relations'][a][e]['distance']<5.8 for e,v in foes.items())
