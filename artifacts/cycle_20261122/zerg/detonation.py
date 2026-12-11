"""Estimate and reserve the location of future Zerg Baneling impact against moving SC2 units."""
from cycle_policy import *
from coord import Policy as Belief
class Impact:
    needs_base=False
    def __init__(self,name):
        self.name=name.split('_')[1];self.base=Old('forecast');self.targets={};self.prev={};self.age=0;self.lock={};self.last={}
    def act(self,s,unused):
        out,log=self.base.act(s,None);self.age+=1
        aa={a:u for a,u in s['allies'].items() if u['alive']};ee=s['visible_enemies'];r=s['relations'];banes=[a for a,u in aa.items() if typ(u)==BANE]
        if not ee or not banes:return out,log
        Belief.targets_now(self,aa,ee);vel={e:[max(-1.5,min(1.5,n-o)) for n,o in zip(xy(v),self.last.get(e,xy(v)))] for e,v in ee.items()};self.last={e:xy(v) for e,v in ee.items()};reserve={};calls=[]
        for a in banes:
            u=aa[a];p=xy(u);legal=[e for e in ee if r[a][e]['smac_attack_available']];opts={1:p,**dirs(s,a)}
            for e in legal:opts[attack(e)]=xy(ee[e])
            back=[b for b in aa if typ(aa[b])!=BANE]
            if not back:continue
            if min(r[a][e]['distance'] for e in ee)>9.5:continue
            def score(j,first,e):
                bp=p;enemypos={f:xy(v) for f,v in ee.items()};exposure=0;done=False
                for t in range(8):
                    target=enemypos[e];goal=first if t==0 else target
                    if t==0 and j==1:nxt=bp
                    else:nxt=vector(bp,goal,min(SPEED[BANE],dist(bp,goal)))
                    for f,v in ee.items():
                        k=typ(v);owner=self.targets.get(f);dest=nxt if owner==a else xy(aa[owner]) if owner in aa else p
                        if dist(enemypos[f],dest)>RADIUS[k]:
                            history=vel[f]
                            if t==0 and hypot(*history)>.35:enemypos[f]=[enemypos[f][h]+history[h] for h in (0,1)]
                            else:enemypos[f]=vector(enemypos[f],dest,min(SPEED[k],dist(enemypos[f],dest)))
                        if k==HYDRA and dist(nxt,enemypos[f])<6.1:exposure+=(7.1 if owner==a else 1.35)
                        if k==LING and owner==a and dist(nxt,enemypos[f])<1.2:exposure+=3.0
                    bp=nxt
                    if dist(bp,enemypos[e])<1.15:done=True;break
                # Splash is centered on the exploding Baneling; shallow discounts protect the same enemy pack against double reservation.
                hit={f:min(max(0,v['health']-reserve.get(f,0)),35 if typ(v)!=BANE else 20)*max(0,min(1,(2.5-dist(bp,enemypos[f]))/1.15)) for f,v in ee.items()}
                reward=sum(hit.values());bodies=sum(x>12 for x in hit.values());h=u['health']
                value=reward*(1 if done else .38)*max(.18,1-.47*exposure/max(8,h))-.78*t-1.4*max(0,exposure-h*.65)+.1*max(0,h-exposure)
                if self.name=='hold' and bodies<2:value-=12
                return value,hit,done
            bs=out[index(a)];oldgoal='e'+str(bs-6) if bs>=6 else min(ee,key=lambda f:r[a][f]['distance'])
            baseline=score(bs,opts.get(bs,p),oldgoal)[0]
            proposals=[]
            for j,q in opts.items():
                targets=['e'+str(j-6)] if j>=6 else ee
                for e in targets:
                    v,hit,done=score(j,q,e);proposals.append((v+.7*(self.lock.get(a)==e),e,j,hit,done))
            v,e,j,hit,done=max(proposals,key=lambda z:z[0]);self.lock[a]=e
            if self.name=='hold' and v<12 and not legal:
                b=min(back,key=lambda b:dist(p,xy(aa[b])));front=xy(aa[b]);goal=vector(front,xy(ee[e]),-.9);j=toward(s,a,goal);hit={};done=False
            elif v<baseline+2.5:continue
            out[index(a)]=j;calls.append([a,e,j,round(v-baseline,2)])
            if done:
                for f,h in hit.items():reserve[f]=reserve.get(f,0)+h
            # Against a predicted high-value burst, avoid assigning surplus ranged damage to already covered targets.
            if self.name=='reserve' and done and v>28:
                for b in back:
                    i=index(b);k=out[i]
                    if k<6:continue
                    f='e'+str(k-6)
                    if reserve.get(f,0)<ee[f]['health']-.5:continue
                    alts=[g for g in ee if r[b][g]['smac_attack_available'] and ee[g]['health']>reserve.get(g,0)+.5]
                    if alts:out[i]=attack(min(alts,key=lambda x:ee[x]['health']-reserve.get(x,0)))
        if calls:log['sc2_bane_impact']=calls
        return out,log
