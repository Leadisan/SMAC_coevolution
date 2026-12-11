"""Reconstruct an enemy readiness prior from public motion and own recent HP deltas."""
from branch import *
from aggro import Tracker
from value import predict,SZ
from dispatch import Router
CLIB=c.CDLL(str(HERE/'timed_world.so'))
CLIB.select_orders_learned.argtypes=[c.POINTER(c.c_double),c.POINTER(c.c_int),c.POINTER(c.c_int),c.POINTER(c.c_int),c.POINTER(c.c_int),c.POINTER(c.c_double),c.c_int,c.c_int,c.c_int,c.c_double,c.c_int]
class EventHistory:
    def __init__(self):self.pos={};self.hp={};self.prev_close={};self.age={};self.lat={};self.disp={}
    def vector(self,t,e,al,en):
        k,q,hp,_=en[e];last=self.pos.get(e,q);delta=dist(last,q);ds=sorted((dist(q,v[1]),a) for a,v in al.items());near,a=ds[0]
        harm=[max(0,self.hp.get(b,v[2])-v[2]) for b,v in al.items()];dam=max(harm,default=0);oldclose=self.prev_close.get(e,near)
        return [k==HYDRA,k==LING,t,near,oldclose,near-oldclose,delta,self.disp.get(e,0),len(en),len(al),len(ds)>1 and ds[1][0] or 20,
                sum(d<(5.9 if k==HYDRA else 1.05) for d,a in ds),dam,self.hp.get(a,al[a][2])-al[a][2],sum(harm),sum(v>1 for v in harm),
                self.age.get(e,0),self.lat.get(e,0),al[a][0],al[a][3],al[a][2],hp]
    def advance(self,t,al,en):
        for e,v in en.items():
            f=self.vector(t,e,al,en);self.age[e]=min(10,self.age.get(e,0)+1) if f[3]<=(5.9 if v[0]==HYDRA else 1.05) else 0
            self.lat[e]=min(10,self.lat.get(e,0)+1) if f[12]<2 else 0
            self.prev_close[e]=f[3];self.disp[e]=f[6];self.pos[e]=v[1]
        self.hp={b:v[2] for b,v in al.items()}
class Policy:
    needs_base=False
    def __init__(self,arm):
        self.arm=arm;self.base=Router('tree1');self.age=0;self.tr=Tracker();self.hist=EventHistory();self.model=json.loads((HERE/'aggro_model.json').read_text())['trees'];self.clock=json.loads((HERE/'clock_model.json').read_text())['trees']
    def act(self,s,old):
        original,log=self.base.act(s,old);self.age+=1
        al={a:[typ(v),xy(v),v['health'],v['weapon_cooldown_loops'],v['max_health']] for a,v in s['allies'].items() if v['alive']};en={e:[typ(v),xy(v),v['health'],None] for e,v in s['visible_enemies'].items()}
        raw=(c.c_double*50)();masks=(c.c_int*55)();inp=(c.c_int*5)(*original);out=(c.c_int*5)();tgt=(c.c_int*5)(*([-1]*5));g=c.c_double();clock=[]
        for a,v in al.items():
            i=index(a);raw[i*5:i*5+5]=[*v[1],v[2],v[3],{LING:1,HYDRA:2,BANE:3}[v[0]]]
            for j in [1,*[int(k) for k in s['movement_candidates'][a]],*[attack(e) for e,r in s['relations'][a].items() if r['smac_attack_available']]]:masks[11*i+j]=1
        for e,v in en.items():
            scores={a:predict(self.tr.vector(e,self.age,a,al,en),self.model) for a in al}
            for a,sc in scores.items():self.tr.score[(a,e)]=sc
            cd=predict(self.hist.vector(self.age-1,e,al,en),self.clock) if v[0]!=BANE else 0.
            owner=max(scores,key=scores.get);tgt[index(e)]=index(owner);i=5+index(e)
            raw[i*5:i*5+5]=[*v[1],v[2],cd,{LING:1,HYDRA:2,BANE:3}[v[0]]];clock.append(round(cd,1))
        self.tr.after(al,en);self.hist.advance(self.age-1,al,en)
        if not en or not any(r['distance']<7.2 for a in al for r in s['relations'][a].values()):return original,log
        CLIB.select_orders_learned(raw,masks,inp,tgt,out,c.byref(g),4 if self.arm=='time4' else 6,1 if self.arm=='time4' else 2,2,6 if self.arm=='time4' else 4,0)
        log['clock_forecast']=[clock,round(g.value,2)];return list(out),log
