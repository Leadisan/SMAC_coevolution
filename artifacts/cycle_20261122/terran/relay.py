"""One injured ground unit draws pursuit; an already ready shooter keeps firing while the patient breaks range."""
from champ import TeamPolicy as Champion
from policy1 import idx,dist,damage,attack,endpoints
class TeamPolicy:
    def __init__(self):
        self.base=Champion();self.patient=None;self.ttl=0;self.variant='default'
    def act(self,s,default):
        o,mode=self.base.act(s,default)
        g={a:u for a,u in s['allies'].items() if u['alive'] and u['unit_type_id']!=54}
        meds={a:u for a,u in s['allies'].items() if u['alive'] and u['unit_type_id']==54}
        f={e:u for e,u in s['visible_enemies'].items() if u['unit_type_id']!=54}
        if len(g)<2 or not f:return o,mode
        injured=[a for a,v in g.items() if v['health_lost_since_previous_decision']>0 and v['health']/v['max_health']<(.96 if self.variant=='early' else .78)]
        if self.patient not in g or self.ttl<=0:
            if not injured:return o,mode
            self.patient=max(injured,key=lambda a:g[a]['health_lost_since_previous_decision']/g[a]['max_health'])
            self.ttl=5 if self.variant=='early' else 3
        a=self.patient;self.ttl-=1;u=g[a];p=u['position'];rr=s['relations'][a]
        threats=[e for e in f if rr[e]['distance']<(5 if f[e]['unit_type_id']==48 else 6)+u['radius']+f[e]['radius']+1.3]
        if not threats:return o,mode
        ready=[e for e in f if rr[e]['smac_attack_available'] and u['weapon_cooldown_loops']<=6 and f[e]['health']<=damage(u,f[e])]
        if ready:return o,mode
        def hs(b):return [e for e in threats if s['relations'][b][e]['in_weapon_range'] and g[b]['weapon_cooldown_loops']<=8]
        supports={b:hs(b) for b in g if b!=a and hs(b)}
        if not supports:return o,mode
        # Gaps at a multistep forecast endpoint; a pursuer chasing the patient
        # for that interval should stay in a supporter's weapon envelope.
        def rank(q):
            vec=[q[j]-p[j] for j in range(2)]
            z=[max(1,min(31,p[j]+3.0*vec[j])) for j in range(2)]
            def evaluate(e):
                foe=f[e];fp=foe['position'];radius=(5 if foe['unit_type_id']==48 else 6)+u['radius']+foe['radius']
                d=dist(z,fp);margin=d-radius
                t=min(3.1,max(0,margin))
                follow=[v+(w-v)*t/max(.01,d) for v,w in zip(fp,z)]
                cov=min(dist(g[b]['position'],follow)-(5 if g[b]['unit_type_id']==48 else 6)-g[b]['radius']-foe['radius'] for b in supports)
                return min(2.2,margin)-.35*max(0,cov)
            safety=min(evaluate(e) for e in threats)
            heal=min((max(0,dist(z,v['position'])-4.7) for v in meds.values()),default=0)
            border=max(0,2-min(z[0],z[1],32-z[0],32-z[1]))
            return safety-.17*heal-.22*border
        opts=list(endpoints(s,a))
        if not opts:return o,mode
        step,point=max(opts,key=lambda op:rank(op[1]))
        if rank(point)<rank(p)+.18:return o,mode
        o[idx(a)]=step
        for b,options in supports.items():
            if o[idx(b)]>=6:continue
            direct=[e for e in options if s['relations'][b][e]['smac_attack_available']]
            if direct:o[idx(b)]=attack(min(direct,key=lambda e:f[e]['health']/damage(g[b],f[e])))
            else:o[idx(b)]=1
        return o,'patient_'+a
