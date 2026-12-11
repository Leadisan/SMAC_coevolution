"""Estimate the map computer's current attack target from public motion or damage history."""
from pathlib import Path
import json,math
from candidate import *
from dispatch import Router
HERE=Path(__file__).resolve().parent

class Tracker:
    def __init__(self):self.prev={};self.anchor={};self.score={}
    def vector(self,f,i,a,al,en):
        v=en[f];u=al[a];ep=v[1];p=u[1]
        ds={b:dist(w[1],ep) for b,w in al.items()}
        dq=ds[a];first=self.anchor.get(f)
        delta=dist(self.prev.get(f,ep),ep);old=self.prev.get(f,ep)
        def heading(q):
            d=dist(q,old);return ((q[0]-old[0])*(ep[0]-old[0])+(q[1]-old[1])*(ep[1]-old[1]))/(.02+d*delta)
        hps=[self.prev.get((b,'hp'),z[2])-z[2] for b,z in al.items()]
        hp_l=self.prev.get((a,'hp'),u[2])-u[2]
        return [min(i,50),v[0],u[0],dq,dq-min(ds.values()),sum(x<dq-.05 for x in ds.values()),heading(p),max(0,delta),hp_l,max(hps),u[2]/u[4],len(al),len(en),
                first.get(a,20) if first else dq,(first.get(a,20)-min(first.values())) if first else dq-min(ds.values()),
                self.score.get((a,f),.2),dq<=(6 if v[0]==HYDRA else 1.05),sum(x<=(6 if v[0]==HYDRA else 1.05) for x in ds.values()),heading(p)-max(heading(w[1]) for w in al.values())]
    def after(self,al,en):
        for f,v in en.items():
            if f not in self.anchor:self.anchor[f]={a:dist(v[1],u[1]) for a,u in al.items()}
            self.prev[f]=v[1]
        for a,u in al.items():self.prev[(a,'hp')]=u[2]

class Policy:
    needs_base=False
    def __init__(self,arm):self.arm=arm;self.tr=Tracker();self.base=Router('tree1');self.model=json.loads((HERE/'aggro_model.json').read_text())['trees'];self.age=0;self.bait=None;self.hold=0;self.last=None
    def act(self,s,_):
        from value import predict
        orders,log=self.base.act(s,_);self.age+=1
        al={a:[typ(v),xy(v),v['health'],v['weapon_cooldown_loops'],v['max_health']] for a,v in s['allies'].items() if v['alive']}
        en={e:[typ(v),xy(v),v['health'],None] for e,v in s['visible_enemies'].items()}
        chosen={};hazard={a:0 for a in al}
        for f,v in en.items():
            score={a:predict(self.tr.vector(f,self.age,a,al,en),self.model) for a in al}
            for a in score:self.tr.score[(a,f)]=score[a]
            owner=max(score,key=score.get)
            if score[owner]>.4:
                reach=6 if v[0]==HYDRA else 1.05
                d=dist(al[owner][1],v[1]);possible=max(0,1-max(0,d-reach)/6)
                hazard[owner]+=score[owner]*(12 if v[0]==HYDRA else 5 if v[0]==LING else 35)*possible
                chosen[f]=owner
        self.tr.after(al,en)
        if self.bait not in al:self.hold=0;self.bait=None
        if len(al)<2 or not en:return orders,log
        if self.hold<=0:
            pool=[a for a,u in al.items() if u[0]!=BANE and hazard[a]>(.32 if self.arm=='aggro_lo' else .42)*u[2] and
                  any(s['relations'][b][f]['smac_attack_available'] for b in al if b!=a for f in en if chosen.get(f)==a)]
            if not pool:return orders,log
            self.bait=max(pool,key=lambda b:hazard[b]/max(al[b][2],1));self.hold=2 if self.arm=='aggro_short' else 5
        self.hold-=1;a=self.bait;u=al[a];threats=[f for f in en if chosen.get(f)==a]
        if not threats:self.hold=0;return orders,log
        if self.arm=='aggro_short' and u[0]==HYDRA and u[3]<=8 and any(s['relations'][a][e]['smac_attack_available'] and v[2]<=12.1 for e,v in en.items()):return orders,log
        centerpt=center([v[1] for b,v in al.items() if b!=a])
        def quality(p):
            minrange=min(dist(p,en[f][1])-(6 if en[f][0]==HYDRA else 1.05) for f in threats)
            maxrange=max(dist(p,en[f][1]) for f in threats)
            return min(4.5,minrange)+.13*min(9,maxrange)-.19*max(0,dist(p,centerpt)-6)+.20*min(3,p[0],32-p[0],p[1],32-p[1])
        opts=[(quality(p)+.1*(self.last==k),k) for k,p in dirs(s,a).items()]
        if opts and max(opts)[0]>quality(u[1])+.13:
            self.last=max(opts)[1];orders[index(a)]=self.last;log.update(aggro_owner=a,estimated_danger=round(hazard[a],1))
        return orders,log
