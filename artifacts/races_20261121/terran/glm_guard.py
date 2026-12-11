"""GLM feedback 2: one ready volley allocation and suppress unsupported contact."""
import math
from policy1 import TeamPolicy as Opening,dist,idx,attack,damage,towards,center
from policy2 import TeamPolicy as Mark
class TeamPolicy:
    def __init__(self):
        self.inner=None;self.t=0
    def act(self,s,base):
        self.t+=1;live={a:u for a,u in s['allies'].items() if u['alive']};troops={a:u for a,u in live.items() if u['unit_type_id']!=54}
        if self.inner is None:
            self.spread=max(dist(a['position'],b['position']) for a in live.values() for b in live.values())>6
            self.inner=Mark() if self.spread else Opening()
            if self.spread:self.inner.preset='mark'
            else:self.inner.mode='dodge'
        out,_=self.inner.act(s,base)
        foes={e:u for e,u in s['visible_enemies'].items() if u['unit_type_id']!=54}
        reach={a:[e for e in foes if s['relations'][a][e]['smac_attack_available']] for a in troops}
        budget={e:sum(damage(u,foes[e]) for a,u in troops.items() if e in reach[a] and u['weapon_cooldown_loops']<=s['step_mul']) for e in foes}
        reserve={e:0 for e in foes}; changed=[]
        for a in sorted(troops,key=lambda k:(len(reach[k]),troops[k]['weapon_cooldown_loops'],k)):
            act=out[idx(a)];u=troops[a];p=u['position']
            if act>=6 and u['weapon_cooldown_loops']<=8 and reach[a]:
                core='e'+str(act-6)
                if core not in foes:continue
                if reserve[core]>=foes[core]['health']:
                    viable=[e for e in reach[a] if reserve[e]<foes[e]['health']]
                    if viable:
                        target=min(viable,key=lambda e:((foes[e]['health']-reserve[e])/max(1,budget[e]),e));out[idx(a)]=attack(target);core=target;changed.append('deconflict')
                reserve[core]+=damage(u,foes[core])
            if self.spread and self.t<=12 and foes and len(troops)>1:
                others=[b for b in troops if b!=a];peer=min(others,key=lambda b:dist(p,troops[b]['position']))
                if dist(p,troops[peer]['position'])<=5.3:continue
                finish=[e for e in reach[a] if foes[e]['health']<=damage(u,foes[e])*2 and u['weapon_cooldown_loops']<=8]
                if finish:out[idx(a)]=attack(min(finish,key=lambda e:foes[e]['health']));changed.append('finish')
                elif act<6 and any(s['relations'][a][e]['distance']<8.5 for e in foes):
                    out[idx(a)]=towards(s,a,troops[peer]['position']);changed.append('rally')
        return out,'+'.join(sorted(set(changed))) if changed else 'layout'
