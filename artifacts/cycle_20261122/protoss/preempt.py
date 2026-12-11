"""Pre-contact cover when two visible pursuers converge on the same SC2 unit."""
from public import *
class TeamPolicy:
    def __init__(self,variant):self.variant=variant;self.base=expanded_switch.TeamPolicy('expanded_switch');self.last_en={};self.spent=set();self.age=0
    def act(self,payload,base_actions):
        s=payload['state'];row=to_row(payload);us=row['allies'];en=row['visible_enemies'];old=self.base.act(payload,base_actions);self.age+=1;self.telemetry={};prev=self.last_en;self.last_en={e:v[1] for e,v in en.items()}
        if len(us)<4 or len(self.spent)>=2 or not en:return old
        ls=public(s);offers=[]
        for a,u in us.items():
            if a in self.spent or u[0]==4:continue
            p=u[1];i=idx(a);candidate=[]
            for e,v in en.items():
                if e not in prev or gap(v,u)>2:continue
                near=sorted((dist(x[1],v[1]),k) for k,x in us.items());d=dist(p,v[1]);closing=dist(p,prev[e])-d
                if near[0][0]+1.2<d or closing<.18:continue
                candidate.append(e)
            if len(candidate)<2:continue
            def helping(e):return [b for b in us if b!=a and legal(row,b,e)]
            e=max(candidate,key=lambda k:len(helping(k)));helpers=helping(e)
            if len(helpers)<1 or (self.variant=='early_trade' and not any(us[b][4]<=8 for b in helpers)):continue
            if old[i]>=6 and total(en.get(f'e{old[i]-6}',[0,(),999,0]))<=damage(u,en[e]):continue
            def utility(pos):
                val=0.
                for k in candidate:
                    t=en[k];margin=dist(pos,t[1])-RANGE[t[0]]-RADIUS[t[0]]-RADIUS[u[0]];val+=damage(t,u)*min(2.,max(-1.5,margin))*.4
                own=min(max(0.,dist(pos,v[1])-RANGE[u[0]]-RADIUS[u[0]]-RADIUS[v[0]]) for v in en.values());val-=.3*damage(u,en[e])*own/(1+u[4]/8)
                val-=1.8*max(0.,min(dist(pos,us[b][1]) for b in helpers)-4.5);return val
            options=[(utility(q),j) for j,q in tools.destinations(s,a)];
            if not options:continue
            v,m=max(options);adv=v-utility(p);cost=6. if old[i]>=6 and u[4]<=8 else 2.
            if adv<=cost or m==old[i]:continue
            offers.append((adv-cost,a,e,m,helpers))
        if not offers:return old
        val,a,e,m,helpers=max(offers);self.spent.add(a);out=old.copy();out[idx(a)]=m
        if self.variant=='early_focus':
            for b in helpers:
                if us[b][4]<=8:out[idx(b)]=6+idx(e)
        self.telemetry=dict(actor=a,target=e,partners=helpers,old=old[idx(a)],new=m,estimated_margin=round(val,3));return out
