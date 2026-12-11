"""Keep an idle long-range shooter entering a common firing line without repeatedly pushing into teammates."""
from champ import TeamPolicy as Champion
from policy1 import idx,dist,damage,attack,endpoints
class TeamPolicy:
    def __init__(self):
        self.old=Champion();self.last={};self.stuck={};self.side={}
    def act(self,s,default):
        out,mode=self.old.act(s,default)
        own={a:u for a,u in s['allies'].items() if u['alive']}
        guns={a:u for a,u in own.items() if u['unit_type_id']!=54}
        foe={e:u for e,u in s['visible_enemies'].items() if u['unit_type_id']!=54}
        for a,u in guns.items():
            i=idx(a);p=u['position'];prev,act=self.last.get(a,(p,1))
            if act in (2,3,4,5) and dist(prev,p)<.32:self.stuck[a]=self.stuck.get(a,0)+1
            else:self.stuck[a]=0
            if not foe or u['weapon_cooldown_loops']>5 or any(s['relations'][a][e]['in_weapon_range'] for e in foe):continue
            scored=[]
            for e,v in foe.items():
                rel=s['relations'][a][e]
                covering=sum(other!=a and s['relations'][other][e]['in_weapon_range'] for other in guns)
                gap=rel['distance']-(5 if u['unit_type_id']==48 else 6)-u['radius']-v['radius']
                if gap>4.5 or covering==0:continue
                scored.append((gap+.012*v['health']-.75*covering,e))
            if not scored:continue
            e=min(scored)[1];target=foe[e]['position']
            def score(q):
                crowd=sum(max(0,1.2-dist(q,v['position'])) for b,v in guns.items() if b!=a)
                return -dist(q,target)-1.25*crowd
            opts=list(endpoints(s,a))
            if not opts:continue
            if self.stuck.get(a,0)>=1 and act in (2,3,4,5):
                alts=[(k,q) for k,q in opts if k in ((4,5) if act in (2,3) else (2,3))]
                if alts:opts=alts
            best=max(opts,key=lambda op:score(op[1]))
            if score(best[1])>=score(p)-(.95 if self.stuck.get(a,0) else -.15):
                out[i]=best[0];mode='firing_line_'+a
        self.last={a:(v['position'],out[idx(a)]) for a,v in guns.items()}
        return out,mode
