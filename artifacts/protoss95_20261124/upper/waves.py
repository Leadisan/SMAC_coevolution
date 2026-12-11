"""GLM round two: bind two groups and hand the attack from the leading pair to three reserves."""
import math
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import controller as glm

class TeamPolicy:
    def __init__(self,variant):
        if variant not in ('waves_raw','waves_ready','waves_delay','crossfire_revised'):
            raise ValueError(variant)
        self.variant=variant
        self.inc=glm.giant_cover_switch.TeamPolicy('giant_cover_switch')
        self.turn=0;self.started=None;self.a=[];self.b=[];self.targets=();self.mark=None
        self.last={};self.finished=False;self.waited=False;self.lost=0
        self.telemetry={}
        if variant=='crossfire_revised': self.cross=glm.TeamPolicy('crossfire54')

    def revised(self,s,us,foes,orders):
        old=list(orders);self.cross.crossfire(s,us,foes,orders)
        if self.cross.binding is None:return
        a,b,c,e=self.cross.binding;u=us[a];p=u['position']
        ready=u['weapon_cooldown_loops']<=8
        own=[t for t in foes if glm.tools.legal_shot(s,a,t)]
        options=list(glm.tools.destinations(s,a))
        support=sum(glm.distance(p,v['position'])<=4 for k,v in us.items() if k!=a)
        all_safer=any(all(glm.distance(q,v['position'])>=glm.distance(p,v['position'])+1 for v in foes.values()) for _,q in options)
        if ready and own and glm.fraction(u)>=.35 and support>=2 and not all_safer:
            if old[glm.index(a)]>=6 and 'e'+str(old[glm.index(a)]-6) in own:
                orders[glm.index(a)]=old[glm.index(a)]
            else:orders[glm.index(a)]=glm.shot(min(own,key=lambda t:glm.hp(foes[t])))
        elif options:
            def key(m):
                _,q=m
                allies=[v['position'] for k,v in us.items() if k!=a and v['weapon_cooldown_loops']<=8]
                return (sum(glm.distance(q,v['position'])-glm.distance(p,v['position']) for v in foes.values()),
                        any(glm.distance(q,v)<=4 for v in allies),-m[0])
            best=max(options,key=key)
            if key(best)[0]>.05:orders[glm.index(a)]=best[0]

    def waves(self,s,us,foes,orders):
        if self.finished:return
        if len(us)!=5 or any(glm.fraction(v)<.45 for v in us.values()):
            self.finished=True;return
        if self.started is None:
            if len(foes)<2:return
            if self.variant=='waves_delay' and not self.waited:
                self.waited=True;return
            rank=sorted(us,key=lambda k:(us[k]['weapon_cooldown_loops'],glm.hp(us[k]) if self.variant=='waves_raw' else -glm.fraction(us[k]),k))
            self.a,self.b=rank[:2],rank[2:];self.started=self.turn
            ac=glm.avg([us[k]['position'] for k in self.a])
            self.targets=(min(foes,key=lambda e:min(glm.distance(foes[e]['position'],us[b]['position']) for b in self.b)),
                          min(foes,key=lambda e:glm.distance(foes[e]['position'],ac)))
        if self.turn-self.started>=10:
            self.finished=True;return
        t,support=self.targets
        if len(foes)<2 or t not in foes or support not in foes:
            self.lost+=1
            if self.lost>=3:self.finished=True
            return
        self.lost=0
        if self.mark is None and any(k in self.last and us[k]['weapon_cooldown_loops']>max(0,self.last[k]-8)+.5 for k in self.a):
            self.mark=self.turn
        ec=glm.avg([f['position'] for f in foes.values()]);bc=glm.avg([us[k]['position'] for k in self.b]);dv=[ec[i]-bc[i] for i in (0,1)]
        length=max(.2,math.hypot(*dv));pole=[max(2,min(30,ec[i]+3*dv[i]/length)) for i in (0,1)]
        for k in self.a:
            i=glm.index(k); r=s['relations'][k][t];u=us[k]
            if r['smac_attack_available'] and (r['in_weapon_range'] or self.mark is not None):
                orders[i]=glm.shot(t)
            else:orders[i]=glm.toward(s,k,pole,orders[i])
        for k in self.b:
            i=glm.index(k);rel=s['relations'][k][support]
            if self.variant!='waves_raw' and us[k]['weapon_cooldown_loops']<=8 and any(glm.tools.legal_shot(s,k,e) for e in foes):
                continue
            if self.mark is None:
                orders[i]=glm.shot(support) if self.turn==self.started and rel['smac_attack_available'] else 1
            elif self.turn>=self.mark:
                if rel['smac_attack_available']:orders[i]=glm.shot(support)
                else:orders[i]=glm.toward(s,k,foes[support]['position'],orders[i])

    def act(self,payload,base):
        s=payload['state'];original=self.inc.act(payload,base);out=list(original)
        live={k:v for k,v in s['allies'].items() if v['alive']};foes=s['visible_enemies'];self.turn+=1
        if self.variant=='crossfire_revised':self.revised(s,live,foes,out)
        else:self.waves(s,live,foes,out)
        self.last={k:u['weapon_cooldown_loops'] for k,u in live.items()}
        self.telemetry={'skill':self.variant,'lead':self.a,'rear':self.b,'enemy':self.targets,'first_lead_fire_visible':self.mark,
                        'changed':[i for i,(a,b) in enumerate(zip(original,out)) if a!=b]}
        return out
