"""One-/two-/three-unit exchange, choose an executable focus and protect a reload."""
from candidate import *
from dispatch import Router
MODE={'single4':(1,4),'single8':(1,8),'single_stop':(1,99),'pair_end':(2,8),'triple_end':(3,8),'end_all':(3,5)}
class Policy:
    needs_base=False
    def __init__(self,arm):self.arm=arm;self.n,self.cd=MODE[arm];self.base=Router('tree1');self.focus=None
    def act(self,s,old):
        out,log=self.base.act(s,old);live={a:u for a,u in s['allies'].items() if u['alive']};foes=s['visible_enemies']
        if not 0<len(live)<=self.n or not foes:return out,log
        def score(e):
            f=foes[e]; n=sum(s['relations'][a][e]['smac_attack_available'] for a in live)
            volley=sum((12 if typ(v)==HYDRA else 35 if typ(v)==BANE else 5) for a,v in live.items() if s['relations'][a][e]['smac_attack_available'])
            near=min(s['relations'][a][e]['distance'] for a in live)
            return (0 if volley>=f['health'] else 1 if n==len(live) else 2, f['health']/max(5,volley)-.5*(self.focus==e)+.13*near)
        self.focus=min(foes,key=score);e=self.focus;f=foes[e]
        for a,u in live.items():
            i=index(a);r=s['relations'][a];cd=u['weapon_cooldown_loops'];kind=typ(u);pos=xy(u);opts=dirs(s,a)
            close=[v for v in foes.values() if typ(v)!=HYDRA and dist(xy(v),pos)<3.2]
            if kind==HYDRA and cd>self.cd and close and self.arm!='single_stop':
                def safe(q):return min(dist(q,xy(v)) for v in close)-.3*max(0,dist(q,xy(f))-4.8)
                routes=[(safe(q),k) for k,q in opts.items() if dist(q,xy(f))<5.5]
                if routes and max(routes)[0]>safe(pos)+.12:
                    out[i]=max(routes)[1];continue
            if r[e]['smac_attack_available']:out[i]=attack(e);continue
            if kind==HYDRA and r[e]['in_weapon_range'] is True:
                out[i]=1;continue
            if self.arm=='single_stop' and cd>8 and not r[e]['smac_attack_available']:out[i]=1;continue
            out[i]=toward(s,a,xy(f))
        log['endgame']=[len(live),e];return out,log
