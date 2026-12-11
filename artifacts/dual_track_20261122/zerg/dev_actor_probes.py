"""Replay two development-only openings from index zero; isolate actors and duration."""
import sys
sys.dont_write_bytecode=True
from run_dual import HERE,native,stock,factory,reuse_engine,sha
from dual_policy import DualPolicy
from audit_dual import load,pair,save
CASES={16:('new',8,'u0','u1','e1',2),23:('guardtree',14,'u2','u4','e4',4)}
class Intervention:
    needs_base=False
    def __init__(self,name):
        _,i,who,time=name.split('_')
        self.i=int(i);self.who=who;self.time=time;self.t=0
        arm,self.start,self.actor,self.partner,self.target,limit=CASES[self.i]
        self.limit=1 if time=='one' else limit
        self.policy=DualPolicy(arm)
    def act(self,state,old):
        proposed,log=self.policy.act(state,None)
        base=log['base'];out=base.copy()
        event=log['entry'] or log['tree']
        if self.start<=self.t<self.start+self.limit and event:
            assert (event['actor'],event['partner'],event['enemy'])==(self.actor,self.partner,self.target)
            for i in range(5):
                if self.who=='both' or ('u'+str(i))==({'actor':self.actor,'helper':self.partner}.get(self.who)):
                    out[i]=proposed[i]
        self.t+=1
        return out,{'base':base,'entry':event if event and 'remaining' in event else None,'tree':event if event and 'remaining' not in event else None}
def build(name):
    return Intervention(name) if name.startswith('probe_') else factory(name)
if __name__=='__main__':
    stock.make_policy=build
    with reuse_engine():
        for i in CASES:
            for who in ('actor','helper','both'):
                for n in ('one','window'):
                    arm=f'probe_{i}_{who}_{n}';native.native(('develop',arm,i))
    report={}
    for i,(ref,step,a,b,e,_) in CASES.items():
        old=load('develop','forecast',i);target=load('develop',ref,i);ri={}
        for who in ('actor','helper','both'):
            for n in ('one','window'):
                arm=f'probe_{i}_{who}_{n}'; candidate=load('develop',arm,i)
                comp=pair(old,candidate)
                ri[who+'_'+n]=dict(outcome=comp['new'],first_actual=comp['first'],at_four={k:v for k,v in candidate[1][step+4][1].items() if k in (a,b)})
                if who=='both' and n=='window':
                    assert [r[:4] for r in target[1]]==[r[:4] for r in candidate[1]]
                    assert comp['new']==target[0]['outcome']
        report[old[0]['seed']]=dict(original=old[0]['outcome'],tested=target[0]['outcome'],step=step,actor=a,partner=b,enemy=e,branches=ri)
    save(HERE/'dev_actor_checks.json',report)
