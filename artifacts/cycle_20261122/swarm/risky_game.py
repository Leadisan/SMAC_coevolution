"""SC2 Zerg: after the incumbent flags a threatened position, test a short, typed coordinated finish."""
import json,math
from candidate import HYDRA,LING,BANE,index,attack,typ,xy,dirs,toward
from baseline_outlook import HERE,Outlook,frame,tree_prob
from forecast import Policy as Old
SPD={HYDRA:1.125,LING:1.475,BANE:1.25}
R={HYDRA:5.85,LING:1.,BANE:1.1}
DM={HYDRA:12.,LING:5.,BANE:34.}
class Controller:
    needs_base=False
    def __init__(self,name):
        self.mode=name.removeprefix('chance_');self.inc=Old('forecast');self.risk=Outlook()
        self.model=json.loads((HERE/'outlook_frozen.json').read_bytes())['models'];self.focus=None;self.lock=0;self.tick=0;self.last={};self.last_hurt=-100
    def act(self,s,_):
        base,old=self.inc.act(s,None);self.tick+=1
        al={a:v for a,v in s['allies'].items() if v['alive']};en=s['visible_enemies']
        x=self.risk.observe(frame(al,en));previous=self.last;self.last={e:xy(v) for e,v in en.items()}
        if not en:return base,old
        if self.lock<=0 or self.focus not in en:
            self.lock=0
            if min(z['distance'] for a in al for z in s['relations'][a].values())>8.5:return base,old
            prob=max(sum(tree_prob(t,x) for t in ts)/len(ts) for ts in self.model)
            if prob>(.45 if self.mode=='early' else .32):return base,old
            def focus_cost(e):
                foe=en[e];events=[]
                for a,u in al.items():
                    kind=typ(u);gap=max(0,s['relations'][a][e]['distance']-R[kind]);eta=gap/SPD[kind]
                    ready=max(eta,(u['weapon_cooldown_loops'] or 0)/8)
                    damage=DM[kind]
                    if kind==BANE and typ(foe)==BANE:damage=18.
                    for j in range(1 if kind==BANE else 6):events.append((ready+j*(1.0 if kind==LING else 1.55),damage))
                h=foe['health'];finish=16.
                for t,d in sorted(events):
                    h-=d
                    if h<.5:finish=t;break
                pressure=sum(s['relations'][a][e]['distance']<=R[typ(foe)]+1 for a in al)
                return finish-.38*pressure-.8*(typ(foe)==BANE)-.45*(typ(foe)==HYDRA),finish
            self.focus=min(en,key=focus_cost);self.lock=4 if self.mode!='duel' else 2
        self.lock-=1;e=self.focus;enemy=en[e];q=xy(enemy);result=base.copy()
        for a,u in al.items():
            k=typ(u);rel=s['relations'][a][e];j=index(a);p=xy(u);cd=u['weapon_cooldown_loops'] or 0
            if self.mode=='duel' and (k!=HYDRA or len(al)>2):continue
            hit=u.get('health_lost_since_previous_decision') or 0
            if len(al)==len(en)==1 and k==typ(enemy)==HYDRA and 9<hit<15:self.last_hurt=self.tick
            if k==HYDRA and self.mode=='duel' and cd>8 and len(al)==len(en)==1 and self.tick-self.last_hurt>=2 and rel['distance']>R[k]-.9:
                opts=dirs(s,a)
                if opts and max(math.dist(v,q) for v in opts.values())>R[k]+.7:
                    result[j]=max(opts,key=lambda act:math.dist(opts[act],q));continue
            if rel['smac_attack_available']:result[j]=attack(e)
            elif k==HYDRA and rel['distance']<=R[k]+.05 and cd<=9:
                result[j]=1
            else:
                pos=previous.get(e,q);goal=[max(.8,min(31.2,k0+max(-1.3,min(1.3,k0-last)))) for k0,last in zip(q,pos)]
                result[j]=toward(s,a,goal)
        return result,dict(target=e,remaining=self.lock,original=base)
