from branch import *
from aggro import Tracker
from value import predict
LIB=c.CDLL(str(HERE/'lure.so'));LIB.plan_lure.argtypes=[c.POINTER(c.c_double),c.POINTER(c.c_int),c.POINTER(c.c_double),c.c_int,c.c_int,c.c_double];LIB.plan_lure.restype=c.c_int
class Policy:
    needs_base=False
    def __init__(self,arm):
        self.arm=arm;self.base=Forecast('forecast');self.tr=Tracker();self.model=json.loads((HERE/'aggro_model.json').read_text())['trees'];self.age=0
    def act(self,s,old):
        orders,log=self.base.act(s,old);self.age+=1
        al={a:[typ(v),xy(v),v['health'],v['weapon_cooldown_loops'],v['max_health']] for a,v in s['allies'].items() if v['alive']};en={e:[typ(v),xy(v),v['health'],None] for e,v in s['visible_enemies'].items()}
        pr={e:{a:predict(self.tr.vector(e,self.age,a,al,en),self.model) for a in al} for e in en}
        self.tr.after(al,en)
        for e,vals in pr.items():
            for a,v in vals.items():self.tr.score[(a,e)]=v
        if len(al)<2 or not en:return orders,log
        choices=[]
        for a,u in al.items():
            if u[0]==BANE:continue
            chase=[e for e in en if pr[e][a]>=max(pr[e].values())-.04 and pr[e][a]>.36]
            if not chase:continue
            risk=0
            for e in chase:
                k,pos,h,_=en[e];d=dist(u[1],pos);r=5.88 if k==HYDRA else 1.03
                if d>r+6.5:continue
                risk+=pr[e][a]*(7 if k==HYDRA else 3.4 if k==LING else 15)*max(.30,1.-max(0,d-r)/9.)
            own=(6.9 if u[0]==HYDRA else 3.3)*float(any(s['relations'][a][e]['smac_attack_available'] for e in en))
            cost=own*(.9 if self.arm=='lure_early' else 1.25)+(.55 if u[0]==LING else 1.2)
            if risk<=cost:continue
            if any(s['relations'][a][e]['smac_attack_available'] and en[e][2]<(12.1 if u[0]==HYDRA else 5.2) for e in chase) and u[3]<6:continue
            choices.append((risk-cost,a,chase))
        if not choices:return orders,log
        _,a,chase=max(choices);u=al[a];raw=(c.c_double*40)();legal=(c.c_int*6)();creds=(c.c_double*5)();typid={LING:1,HYDRA:2,BANE:3}
        raw[:3]=[*u[1],typid[u[0]]]
        for n,e in enumerate(chase):v=en[e];raw[5+3*n:8+3*n]=[*v[1],typid[v[0]]];creds[n]=pr[e][a]
        for n,v in enumerate(v for b,v in al.items() if a!=b):raw[23+n*3:26+n*3]=[*v[1],typid[v[0]]]
        for j in s['movement_candidates'][a]:legal[int(j)]=1
        action=LIB.plan_lure(raw,legal,creds,8,32,1.55 if self.arm=='lure_early' else 2.8)
        if action in (2,3,4,5):orders[index(a)]=action;log['lure']=[a,chase,round(max(choices)[0],2)]
        return orders,log
