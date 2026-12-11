"""Learn signed local action choices from matched full-prefix branches of development battles."""
import ctypes as c
import json
from pathlib import Path
from math import dist
from candidate import *
from value import feats,predict,SZ
from forecast import Policy as Forecast
HERE=Path(__file__).resolve().parent
lib=c.CDLL(str(HERE/'response.so'));lib.alternatives.argtypes=[c.POINTER(c.c_double),c.POINTER(c.c_int),c.POINTER(c.c_double)]
def pack(al,en):
    raw=(c.c_double*50)()
    for offset,units in ((0,al),(5,en)):
        for k,v in units.items():
            i=(offset+index(k))*5;raw[i:i+5]=[*v[1],v[2],v[3] or 0,{LING:1,HYDRA:2,BANE:3}[v[0]]]
    return raw
def phi(t,al,en,moves,raw):
    result=(c.c_double*8)();lib.alternatives(raw,(c.c_int*5)(*moves),result)
    A=[feats((t,al,en),a,moves[index(a)]) for a in al]
    # Summarize actor-level feature change separately for each species.
    xs=list(result)
    for k in (LING,HYDRA,BANE):
        rows=[(a,v) for (a,u),v in zip(al.items(),A) if u[0]==k]
        z=[sum(v[i] for a,v in rows) for i in [18,19,20,21,22,23,24,25,26,27,29,30,31,32,33,34,35,38,39,40,41]]
        xs+=z
    targets=[x for x in moves if x>=6]
    xs += [len(set(targets)),max([targets.count(q) for q in set(targets)],default=0)]
    return xs
def fc(t,al,en):
    team=list(al.values());foe=list(en.values())
    return [min(40,t),len(al),len(en),*[sum(v[0]==k for v in vs) for vs in (team,foe) for k in (LING,HYDRA,BANE)],sum(v[2]/SZ[v[0]] for v in team),sum(v[2]/SZ[v[0]] for v in foe),min(dist(v[1],u[1]) for v in team for u in foe),max(dist(v[1],u[1]) for v in team for u in team)]
def cmp(x,y,ctx):
    return ctx+[a-b for a,b in zip(x,y)]
class Policy:
    needs_base=False
    def __init__(self,arm):
        self.initial=Forecast('forecast');self.arm=arm
        self.trees=json.loads((HERE/'branch_model.json').read_text())['trees'];self.age=0
    def act(self,s,old):
        out,log=self.initial.act(s,old);self.age+=1
        slim=lambda v:[typ(v),xy(v),v['health'],v.get('weapon_cooldown_loops')]
        al={a:slim(v) for a,v in s['allies'].items() if v['alive']};en={e:slim(v) for e,v in s['visible_enemies'].items()}
        if not en:return out,log
        ctx=fc(self.age-1,al,en)
        if ctx[-2]>7.2:return out,log
        raw=pack(al,en);oldf=phi(self.age-1,al,en,out,raw);best=0.12 if self.arm=='branch_safe' else .065;chosen=None
        for a in al:
            i=index(a);r=s['relations'][a];opts=[1,*[int(k) for k in s['movement_candidates'][a]],*[attack(e) for e,k in r.items() if k['smac_attack_available']]]
            for k in opts:
                if k==out[i]:continue
                alt=out.copy();alt[i]=k;newf=phi(self.age-1,al,en,alt,raw);z=cmp(newf,oldf,ctx);rev=cmp(oldf,newf,ctx)
                v=.5*(predict(z,self.trees)-predict(rev,self.trees))
                if v>best:chosen=alt;best=v
        if chosen:out=chosen;log['branch_est']=round(best,3)
        return out,log
