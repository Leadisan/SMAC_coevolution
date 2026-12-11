"""Local Zerg 5v5 options. All runtime data come from team-visible observations."""
import json
from math import dist
from pathlib import Path
from macros import bind, perform, Old
from candidate import HYDRA, LING, BANE, dirs, index, toward, xy, typ

HERE = Path(__file__).resolve().parent
from value_features import OPTIONS, describe, score

def slim(units):
    return {k:[typ(v),xy(v),v['health'],v.get('weapon_cooldown_loops',0)] for k,v in units.items() if v.get('alive',True)}

class JointEntry:
    """Bind a front unit, visible focus and a trailing Hydralisk; release the front when the partner covers."""
    def __init__(self,strict=False):
        self.roles=None
        self.left=0
        self.used=False
        self.strict=strict
    def propose(self,s,orders,t):
        live={a:u for a,u in s['allies'].items() if u['alive']}
        foes=s['visible_enemies']
        r=s['relations']
        if not self.roles and (self.used or len(live)!=5 or t>18 or not foes):
            return orders,None
        if self.roles is None:
            options=[]
            for a,u in live.items():
                if typ(u)==BANE:continue
                for e,v in foes.items():
                    if typ(v)==BANE or not 1.2<r[a][e]['distance']<7.2:continue
                    if r[a][e]['in_weapon_range'] is True and u['weapon_cooldown_loops']<=8:continue
                    if not (orders[index(a)] in dirs(s,a) or orders[index(a)]==6+index(e)):continue
                    if orders[index(a)] in dirs(s,a) and dist(dirs(s,a)[orders[index(a)]],xy(v))>=r[a][e]['distance']-.25:continue
                    if self.strict and orders[index(a)]>=6:continue
                    if any(r[b][e]['in_weapon_range'] is True for b in live if b!=a):continue
                    for b,w in live.items():
                        gap=r[b][e]['distance']-5.88
                        if self.strict and (orders[index(b)]>=6 or w['health']<.8*w['max_health'] or w.get('health_lost_since_previous_decision',0)>0):continue
                        if a==b or typ(w)!=HYDRA or not .05<gap<3.7:continue
                        if w['weapon_cooldown_loops']<=8 and any(r[b][f]['in_weapon_range'] is True for f in foes):continue
                        options.append((gap+.22*r[a][e]['distance'],a,b,e))
            if not options:return orders,None
            _,a,b,e=min(options)
            self.roles=(a,b,e)
            self.left=2
            self.used=True
        a,b,e=self.roles
        if self.left==0 or a not in live or b not in live or e not in foes or r[b][e]['in_weapon_range'] is True:
            self.roles=None
            return orders,None
        out=orders.copy()
        base_ready=any(r[a][f]['in_weapon_range'] is True for f in foes) and live[a]['weapon_cooldown_loops']<=8
        if not base_ready and (out[index(a)] in dirs(s,a) or out[index(a)]==6+index(e)):
            out[index(a)]=1
        if not any(r[b][f]['in_weapon_range'] is True and live[b]['weapon_cooldown_loops']<=8 for f in foes):
            out[index(b)]=toward(s,b,xy(foes[e]))
        self.left-=1
        return out,{'skill':'stagger_contact','actor':a,'partner':b,'enemy':e,'step':t,'remaining':self.left,'changed':out!=orders}

class ConditionalOptions:
    """Choose a four-beat existing macro or shorter attack commitment. One bound option per game."""
    def __init__(self,guarded=False):
        self.guard=json.loads((HERE/'guard_tree.json').read_text())['tree'] if guarded else None
        self.model=json.loads((HERE/'tree.json').read_text())
        self.active=None
        self.used=False
        self.last_cd=None
    def propose(self,s,orders,t):
        if not self.active and (not s['visible_enemies'] or self.used):
            return orders,None
        if self.active is None:
            allies=slim(s['allies']); enemies=slim(s['visible_enemies'])
            choices=[]
            for mode,duration in OPTIONS:
                roles=bind(s,mode)
                if roles is None:continue
                if perform(s,orders,mode,roles,0)[0]==orders:continue
                features=describe(allies,enemies,roles,mode,duration,t)
                gain=score(self.model['tree'],features,mode,duration)
                if gain>self.model['minimum']:
                    choices.append((gain,mode,duration,roles))
            if not choices:return orders,None
            gain,mode,duration,roles=max(choices,key=lambda v:v[0])
            if self.guard is not None:
                f=describe(allies,enemies,roles,mode,duration,t)
                node=self.guard
                while 'feature' in node:
                    node=node['left'] if f[node['feature']]<=node['threshold'] else node['right']
                if not node['accept']:
                    self.used=True
                    return orders,None
            self.active=[mode,duration,roles,0,gain]
            self.used=True
        mode,duration,roles,age,gain=self.active
        a,b,e=roles
        cd=s['allies'][a]['weapon_cooldown_loops']
        if age>=duration or not s['allies'][a]['alive'] or e not in s['visible_enemies'] or (duration==3 and self.last_cd is not None and cd>max(0,self.last_cd-8)+.26):
            self.active=None
            return orders,None
        self.last_cd=cd
        out,valid=perform(s,orders,mode,roles,age)
        self.active[3]+=1
        if not valid:self.active=None
        return out,{'skill':mode,'actor':a,'partner':b,'enemy':e,'duration':duration,'age':age,'value':gain,'changed':out!=orders}

class DualPolicy:
    needs_base=False
    def __init__(self,arm):
        self.arm=arm;self.baseline=Old('forecast');self.t=0
        self.entry=JointEntry(strict=arm in ('refined','refined_both'))
        self.router=ConditionalOptions(guarded=arm in ('guardtree','refined_both')) if arm in ('tree','both','guardtree','refined_both') else None
    def act(self,state,old):
        actions,log=self.baseline.act(state,None)
        out=actions
        entry_event=None
        if self.arm in ('new','refined','both','refined_both'):
            out,entry_event=self.entry.propose(state,actions,self.t)
        tree_event=None
        if self.router and not entry_event:
            out,tree_event=self.router.propose(state,out,self.t)
        self.t+=1
        return out,{'base':actions,'entry':entry_event,'tree':tree_event,'prior':log}
