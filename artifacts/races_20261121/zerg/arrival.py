"""Estimate reinforcements/developing contacts from recent *public* sightings; close if locally supported."""
from branch import *
from value import predict,SZ
class Fog:
    def __init__(self):self.team=None;self.comp=None;self.ever={};self.prev={};self.age={};self.lastcount=0
    def stats(self,t,al,en):
        ps=[u[1] for u in al.values()];cen=center(ps)
        if self.team is None:self.team=ps;self.comp=[u[0] for u in al.values()]
        initial=center(self.team);tight=max(dist(p,q) for p in self.team for q in self.team)<6
        if not en:return None
        ec=center([v[1] for v in en.values()]);near=min(dist(p,v[1]) for p in ps for v in en.values())
        dv=[dist(v[1],self.prev.get(e,v[1])) for e,v in en.items()]
        return [t,tight,len(al),len(en),len(self.ever),len(en)-self.lastcount,near,dist(cen,ec),min(dv),max(dv),
          max(dist(p,q) for p in ps for q in ps),sum(dist(p,q) for p in ps for q in ps)/len(ps)**2,
          *[self.comp.count(k) for k in (LING,HYDRA,BANE)],*[sum(v[0]==k for v in en.values()) for k in (LING,HYDRA,BANE)],
          *[sum(v[0]==k for v in self.ever.values()) for k in (LING,HYDRA,BANE)],min(self.age.get(e,0) for e in en),max(self.age.get(e,0) for e in en),
          min(abs(cen[0]-16),16.),abs(cen[1]-16),dist(cen,initial),sum(v[2]/SZ[v[0]] for v in al.values()),sum(v[2]/SZ[v[0]] for v in en.values())]
    def after(self,en):
        self.lastcount=len(en)
        for e,v in en.items():self.age[e]=self.age.get(e,0)+1;self.ever[e]=v;self.prev[e]=v[1]
class Policy:
    needs_base=False
    def __init__(self,arm):
        self.arm=arm;self.base=Forecast('forecast');self.fog=Fog();self.t=0;self.model=json.loads((HERE/'arrival_model.json').read_text())['trees']
    def act(self,s,old):
        orders,log=self.base.act(s,old);slim=lambda u:[typ(u),xy(u),u['health'],u.get('weapon_cooldown_loops')]
        al={a:slim(v) for a,v in s['allies'].items() if v['alive']};en={e:slim(v) for e,v in s['visible_enemies'].items()};x=self.fog.stats(self.t,al,en);self.t+=1;self.fog.after(en)
        if x is None or len(al)<3 or len(en)>2:return orders,log
        risk=predict(x,self.model)
        if risk<(.61 if self.arm=='fog_wait' else .455):return orders,log
        ep=center([v[1] for v in en.values()]);hp=[u[1] for u in al.values() if u[0]==HYDRA];base=center(hp if hp else [v[1] for v in al.values()]);goal=vector(base,ep,-1.4)
        diff=[]
        for a,u in al.items():
            q=u[1];j=index(a);d=dist(q,ep);rel=s['relations'][a];can=any(v['smac_attack_available'] for v in rel.values())
            if can and (u[0]!=LING or dist(q,base)<5):continue
            if u[0]==HYDRA and any(v['in_weapon_range'] is True for v in rel.values()):new=1
            elif u[0]==BANE:continue
            elif s['movement_candidates'][a].get(str(orders[j])) and dist(dirs(s,a)[orders[j]],ep)>=d-.06:continue
            else:
                allies=[v[1] for b,v in al.items() if b!=a]
                if sum(dist(p,ep)<d+.8 for p in allies)>=2:continue
                if dist(q,goal)<2.3:new=1
                else:new=toward(s,a,goal)
            if new!=orders[j]:diff.append([a,orders[j],new]);orders[j]=new
        if diff:log['arrival']=[round(risk,3),diff]
        return orders,log
