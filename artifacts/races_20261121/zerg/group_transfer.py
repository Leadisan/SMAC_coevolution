"""Transfer a learned two-unit option only to an actual visible, isolated pair supporting the same target."""
from local_net import *
from arrival import Fog
import json
class Policy:
    needs_base=False
    def __init__(self,arm):
        self.inner=Incumbent('screen_snipe');self.model=np.load(HERE/'local_net_2.npz');self.fog=Fog();self.age=0
        self.arrival=json.loads((HERE/'arrival_model.json').read_text())['trees']
    def act(self,s,old):
        from value import predict
        initial,log=self.inner.act(s,old);sl=lambda v:[typ(v),xy(v),v['health'],v.get('weapon_cooldown_loops')]
        al={a:sl(v) for a,v in s['allies'].items() if v['alive']};en={e:sl(v) for e,v in s['visible_enemies'].items()};self.age+=1
        f=self.fog.stats(self.age-1,al,en);self.fog.after(en)
        if len(al)<3 or not en or 'bane_screen' in log or (len(en)<=2 and predict(f,self.arrival)>.4):return initial,log
        picks=[]
        for e,v in en.items():
            reachable=sorted([a for a in al if s['relations'][a][e]['distance']<(7.4 if al[a][0]==HYDRA else 4.0)])
            if len(reachable)!=2 or not any(s['relations'][a][e]['smac_attack_available'] for a in reachable):continue
            third=min((s['relations'][a][e]['distance']-(5.9 if al[a][0]==HYDRA else 1.) for a in al if a not in reachable),default=0)
            if third<3.35:continue
            local={a:al[a] for a in reachable};foe={z:u for z,u in en.items() if min(dist(u[1],al[a][1]) for a in reachable)<9};rows=[self.age-1,local,foe]
            for a in reachable:
                j=index(a);opts=[1,*[int(z) for z in s['movement_candidates'][a]],*[attack(k) for k in foe if s['relations'][a][k]['smac_attack_available']]]
                if initial[j] not in opts:continue
                featureset=[features(rows,a,act,initial) for act in opts];net=self.model;x=np.clip((np.asarray(featureset)-net['mu'])/net['sd'],-5,5)
                for l in range(3):
                    x=x@net[f'w{l}']+net[f'b{l}']
                    if l<2:x=np.maximum(0,x)
                x=x.ravel();i=int(np.argmax(x));margin=float(x[i]-x[opts.index(initial[j])])
                if margin>.16:picks.append((margin,j,opts[i],e,reachable))
        if picks:
            delta,j,k,e,actors=max(picks);initial[j]=k;log['local_pair']=[actors,e,j,k,round(delta,3)]
        return initial,log
