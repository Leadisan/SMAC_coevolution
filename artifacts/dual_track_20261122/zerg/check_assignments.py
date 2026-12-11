"""Fixed-origin two-factor binding probe; selected by observable availability in development only."""
import sys
sys.dont_write_bytecode=True
from run_dual import HERE,stock,factory,native,reuse_engine
from dual_policy import Old
from audit_dual import load,save
import hashlib,json
CASES={13:(13,'u3','u4','e2','e0'),7:(19,'u1','u2','e2','e4')}
class Swap:
    needs_base=False
    def __init__(self,name):
        _,case,arm=name.split('_')
        self.start,self.a,self.b,self.e,self.f=CASES[int(case)]
        self.actor=self.a if arm[0]=='a' else self.b
        self.foe=self.e if arm[1]=='e' else self.f
        self.base=Old('forecast');self.t=0
    def act(self,s,old):
        actions,log=self.base.act(s,None);out=actions.copy()
        if self.t==self.start:
            assert all(s['allies'][a]['alive'] and s['allies'][a]['weapon_cooldown_loops']<=8 for a in [self.a,self.b])
            assert all(s['relations'][a][e]['smac_attack_available'] for a in [self.a,self.b] for e in [self.e,self.f])
            assert out[int(self.a[1:])]==6+int(self.e[1:])
            out[int(self.actor[1:])]=6+int(self.foe[1:])
        self.t+=1
        return out,{'base':actions,'actor':self.actor,'enemy':self.foe}
def make(name):
    return Swap(name) if name.startswith('binding_') else factory(name)
if __name__=='__main__':
    stock.make_policy=make
    with reuse_engine():
        for i in CASES:
            for arm in ('ae','be','af','bf'):
                native.native(('develop',f'binding_{i}_{arm}',i))
    data={}
    for i,(t,a,b,e,f) in CASES.items():
        base,tr,_=load('develop','forecast',i);groups={}
        for arm in ('ae','be','af','bf'):
            ref,tt,p=load('develop',f'binding_{i}_{arm}',i);assert ref['initial']==base['initial']
            assert all(l[:4]==v[:4] for l,v in zip(tr[:t],tt[:t])) and tr[t][:3]==tt[t][:3]
            roles=[a if arm[0]=='a' else b,e if arm[1]=='e' else f]
            first=[j for j,(x,y) in enumerate(zip(tt[t][3],tr[t][3])) if x!=y]
            if arm=='ae':assert [x[:4] for x in tr]==[x[:4] for x in tt]
            delta_cd=[]
            j=roles[0]
            for rr,ss in zip(tt[t:t+4],tt[t+1:t+5]):
                if j in rr[1] and j in ss[1]:
                    delta_cd.append(ss[1][j][3]>max(0,rr[1][j][3]-8)+.25)
            at4=min(t+4,len(tt)-1)
            groups[arm]=dict(chosen=roles,step_orders=tt[t][3],changed_units=first,team_hp4=round(sum(u[2] for u in tt[at4][1].values()),3),visible_enemy_hp4={z:tt[at4][2].get(z,[0,0,None])[2] for z in [e,f]},actor_firing_signals4=sum(delta_cd),out=ref['outcome'],result=str(p.relative_to(HERE)),prefix=hashlib.sha256(json.dumps([x[:4] for x in tt[:t]]+[tt[t][:3]],sort_keys=True).encode()).hexdigest())
        assert len({v['prefix'] for v in groups.values()})==1
        data[base['seed']]=dict(step=t,initial=base['initial'],actor_factors=[a,b],target_factors=[e,f],baseline_orders=tr[t][3],arms=groups)
    save(HERE/'assignment_factorial_dev.json',data)
