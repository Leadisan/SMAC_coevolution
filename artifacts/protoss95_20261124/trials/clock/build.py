"""Freeze an observer-calibrated variant of the original short-horizon evaluator."""
from pathlib import Path
here=Path(__file__).resolve().parent
old=here.parents[1]/'skills'
s=(old/'combat.cpp').read_text()
s=s.replace('if(b[i].alive()) b[i].cd=sample==0?1:cooldown[b[i].type]*.55;', 'if(b[i].alive()) b[i].cd=std::max(0.,b[i].cd+(sample?3.:-2.));')
s=s.replace('int length=mode==1?40:32;','int length=(mode==3?40:32);')
s=s.replace('double threshold=mode==0?6.5:mode==1?11.:13.;','double threshold=mode==3?11.:16.;')
(here/'clock_model.cpp').write_text(s)
s=(old/'policy.py').read_text().replace('ROOT = HERE.parents[2]','ROOT = HERE.parents[3]').replace('MODES = {"volley_clock": 0, "peel_clock": 1, "forward_model": 2}','MODES = {"shot_history": 3,"shot_history_safe": 4}')
s=s.replace('self.mode = MODES[variant]','self.mode = MODES[variant]\n        self.estimator=Estimator()').replace('self.pursuit.update(state)','self.pursuit.update(state)\n        estimates=self.estimator.update(live,foes,self.pursuit.follow)')
s=s.replace('else 0,\n                                         KINDS','else estimates[key],\n                                         KINDS').replace('HERE / "combat.so"','HERE / "clock_model.so"')
s=s.replace('from micro import Track','from micro import Track\nimport math\nimport itertools')
pos=s.index('class Option:')
s=s[:pos]+'''class Estimator:
    """Estimate time until the next opposing shot from public health changes and geometric reach."""
    def __init__(self):
        self.cooldowns={}
        self.previous={}
        self.former={}
    def update(self,live,foes,follow):
        remaining={a:max(0.,self.previous.get(a,u["health"]+u["shield"])-u["health"]-u["shield"]) for a,u in live.items()}
        cd={e:max(0.,self.cooldowns.get(e,0.)-8) for e in foes}
        available=set(e for e in foes if cd[e]<=7)
        for a in sorted(live,key=lambda k:-remaining[k]):
            if remaining[a]<3: continue
            ally=live[a];choices=[]
            for e in sorted(available):
                v=foes[e]; kind=v['unit_type_id']; gap=math.dist(ally['position'],v['position'])-ally['radius']-v['radius']-{4:7,73:.1,74:6}[kind]
                if gap>2.4:continue
                dmg=(16 if kind==73 else (30 if ally['unit_type_id']==73 else 20) if kind==4 else (13 if ally['unit_type_id']==73 else 18))
                if ally['shield']<=0: dmg-=2 if kind in (4,73) else 1
                cost=2.4*max(0.,gap)+1.8*(follow.get(e)!=a)+.2*cd[e]
                choices.append((e,dmg,cost))
            best=(remaining[a],())
            for k in range(1,len(choices)+1):
                for sub in itertools.combinations(choices,k):
                    ids=tuple(q[0] for q in sub)
                    score=abs(sum(q[1] for q in sub)-remaining[a])+sum(q[2] for q in sub)+.25*k
                    if score<best[0]:best=(score,ids)
            for e in best[1]:
                available.discard(e);cd[e]={4:24,73:19.2,74:29.92}[foes[e]['unit_type_id']]-4.
        self.previous={a:u['health']+u['shield'] for a,u in live.items()}
        self.cooldowns=cd
        return cd


'''+s[pos:]
(here/'policy.py').write_text(s)
