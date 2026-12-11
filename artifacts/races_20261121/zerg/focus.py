"""Joint retargeting and short commitments for full volleys; real paths decide admission."""
from branch import *
from intercept import Policy as Intercept
from timing import EventHistory
from aggro import Tracker
from value import predict
LIB=c.CDLL(str(HERE/'focus_world.so'));LIB.score_group.argtypes=[c.POINTER(c.c_double),c.POINTER(c.c_int),c.POINTER(c.c_int),c.POINTER(c.c_int),c.POINTER(c.c_double),c.c_int]
class Policy:
    needs_base=False
    def __init__(self,arm):
        self.arm=arm;self.base=Intercept('screen_snipe');self.tr=Tracker();self.hist=EventHistory();self.clock=json.loads((HERE/'clock_model.json').read_text())['trees'];self.enemy=json.loads((HERE/'aggro_model.json').read_text())['trees'];self.age=0;self.previous=None
    def act(self,s,old):
        original,log=self.base.act(s,old);self.age+=1
        al={a:[typ(v),xy(v),v['health'],v['weapon_cooldown_loops'],v['max_health']] for a,v in s['allies'].items() if v['alive']};en={e:[typ(v),xy(v),v['health'],None] for e,v in s['visible_enemies'].items()}
        actives={a:[e for e,r in s['relations'][a].items() if r['smac_attack_available']] for a in al};tgt=(c.c_int*5)(*([-1]*5));raw=pack(al,en)
        for e,v in en.items():
            sc={a:predict(self.tr.vector(e,self.age,a,al,en),self.enemy) for a in al}
            for a,x in sc.items():self.tr.score[(a,e)]=x
            tgt[index(e)]=index(max(sc,key=sc.get));cd=predict(self.hist.vector(self.age-1,e,al,en),self.clock) if v[0]!=BANE else 0.;raw[(5+index(e))*5+3]=cd
        self.tr.after(al,en);self.hist.advance(self.age-1,al,en)
        if 'bane_screen' in log or len(al)<2 or len(en)<2 or sum(bool(x) for x in actives.values())<2:return original,log
        if not any(len(x)>=2 for x in actives.values()):return original,log
        def forecast(orders):
            committed=(c.c_int*5)(*[(v-1 if v>=6 else -1) for v in orders]);pair=(c.c_double*2)()
            LIB.score_group(raw,(c.c_int*5)(*orders),tgt,committed,pair,8 if self.arm=='focus_joint' else 5)
            return tuple(pair)
        plans={tuple(original)}
        members=[(a,actives[a]) for a in al if len(actives[a]) and al[a][0]!=BANE and (original[index(a)]>=6 or al[a][3]<=6)]
        if len(members)<2:return original,log
        for e in en:
            covering=[a for a,opts in members if e in opts]
            if len(covering)<2:continue
            for mode in range(3):
                out=original.copy();need=en[e][2]
                for a in sorted(covering,key=lambda a:(al[a][3],s['relations'][a][e]['distance'])):
                    if mode!=0 and need<=0:
                        if mode==2:
                            alt=[f for f in actives[a] if f!=e]
                            if alt:out[index(a)]=attack(min(alt,key=lambda f:en[f][2]));continue
                        continue
                    out[index(a)]=attack(e)
                    if al[a][3]<=8:need-=12 if al[a][0]==HYDRA else 5
                plans.add(tuple(out))
        if len(plans)<2:return original,log
        ref=forecast(original);best=5.5 if self.arm=='focus_joint' else 3.25;chosen=None;gain=None
        for alt in sorted(plans):
            if list(alt)==original:continue
            est=forecast(alt);dx=[v-r for v,r in zip(est,ref)];value=.65*sum(dx)/2+.35*min(dx)
            if value>best and min(dx)>-4:chosen=list(alt);best=value;gain=dx
        if chosen:log['joint_focus']=[sum(a!=b for a,b in zip(original,chosen)),[round(v,1) for v in gain]];return chosen,log
        return original,log
