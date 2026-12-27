"""Executable role pairs. Triggers and goals only use the union of public observations."""
from copy import deepcopy
import numpy as np
from paper_coev.coev_v9.primitives_v9 import compute_agent_goal_features_v9
from .common import require, digest

CELLS=('compact_balanced','compact_melee','spread_balanced','spread_melee')
EVENTS=('contact','shared_target','wounded','isolated','clump','dive','midfight','cleanup','pre_spread','fire_edge','march_fire','formed','giant_cover','four_left','front_guard')
PARTNERS=('nearest','nearest_two','healthiest','attackers','ranged','melee','all')
TARGETS=('reachable','weakest','danger','splash')
GUIDES={
    'focus': ('sk_focus_fire','primary','weakest_enemy'),
    'screen': ('sk_frontline_screen','frontline','frontline_intercept'),
    'advance': ('sk_focus_fire','pursuit','closest_threat'),
    'rally': ('sk_regroup_form','regroup','team_centroid'),
    'meet': ('sk_regroup_form','support','isolated_ally'),
    'peel': ('sk_peel_cover','peel','safe_retreat_vec'),
    'space': ('sk_antisplash_spread','ranged_dps','flank_spread'),
    'kite': ('sk_kite_cooldown','ranged_dps','weakest_enemy'),
    'splash': ('sk_focus_fire','primary','enemy_splash_threat'),
}
WEIGHTS=('protect','damage','rendezvous','spacing','crossfire','reentry')
EMPTY=dict(layers=[],background=[])
def layer(k,task,learned=True):
    return dict(skill=k,cells=task['cells'],use='learned' if learned else 'parent',frequency='repeat')
def overlay(plan,k,task,learned=True):
    return dict(layers=[layer(k,task,learned)]+[x for x in plan['layers'] if x['skill']!=k],
                background=deepcopy(plan['background']))
def parents(plan,only=None):
    q=deepcopy(plan)
    for l in q['layers']:
        if only is None or l['skill']==only:
            l['use']='parent'
    return q
def selected(plan):
    return [l['skill'] for l in plan['layers'] if l['use']=='learned']

def events(s):
    ids=np.flatnonzero(s['alive'])
    if len(ids)<2:
        return {}
    phase=s['phase']
    nearest=s['nearest_en_dist']
    first=int(ids[nearest[ids].argmin()])
    out={}
    if s['isolated_ally_id'] is not None:
        out['isolated']=s['isolated_ally_id']
    if phase=='pre_contact' and s['live_spread']>=3.5:
        out['pre_spread']=int(ids[np.linalg.norm(s['xy'][ids]-s['centroid'],axis=1).argmax()])
    if not s['enemy_visible']:
        return out
    edge=ids[s['edge'][ids]]
    if len(edge):out['fire_edge']=int(edge[nearest[edge].argmin()])
    if s['wide'] and s['live_spread']>3.5:
        out['march_fire']=first
    if s['wide'] and (s['live_spread']<=3.5 or s['can_attack'].sum()>=2):
        out['formed']=first
    gi=ids[(s['utypes'][ids]==2)&(nearest[ids]<.95)]
    if len(gi):out['giant_cover']=int(gi[nearest[gi].argmin()])
    if len(ids)==4:out['four_left']=first
    ze=ids[(s['utypes'][ids]==1)&(nearest[ids]<.66)]
    if len(ze):out['front_guard']=int(ze[nearest[ze].argmin()])
    if phase=='first_contact':
        out['contact']=first
    if phase=='mid_battle':
        out['midfight']=first
    if phase=='endgame_low_count':
        out['cleanup']=first
    if s['min_ally_spacing']<2.15:
        out['clump']=first
    hurt=ids[(s['vit'][ids]<.76)&(nearest[ids]<.9)]
    if len(hurt):
        out['wounded']=int(hurt[s['vit'][hurt].argmin()])
    exposed=ids[(s['utypes'][ids]!=1)&(nearest[ids]<.58)]
    if len(exposed):
        out['dive']=int(exposed[s['vit'][exposed].argmin()])
    together=s['shoot'].sum(axis=0)>=2
    if together.any():
        group=ids[s['shoot'][ids][:,together].any(axis=1)]
        out['shared_target']=int(group[s['vit'][group].argmax()])
    return out

def helpers(s,i,kind):
    ids=[int(j) for j in np.flatnonzero(s['alive']) if j!=i]
    ids.sort(key=lambda j:(float(np.square(s['xy'][j]-s['xy'][i]).sum()),j))
    if kind=='all':return ids
    if kind=='nearest_two':return ids[:2]
    if kind=='nearest':return ids[:1]
    if kind=='healthiest':return sorted(ids,key=lambda j:-s['vit'][j])[:1]
    if kind=='attackers':return [j for j in ids if s['can_attack'][j]] or ids[:1]
    return [j for j in ids if (s['utypes'][j]==1)==(kind=='melee')] or ids[:1]

def target(s,lead,mode):
    js=np.flatnonzero(s['visible'])
    if not len(js):return -1
    counts=s['shoot'].sum(axis=0)
    def order(j):
        hp=s['enemy_hp'][j]
        if mode=='reachable':return -counts[j],hp,j
        if mode=='danger':return s['dist'][lead,j],hp,j
        if mode=='splash':return -int(s['is_splash'][:,j].any()),hp,j
        return hp,-counts[j],j
    return int(min(js,key=order))

def augment(s,avail):
    s['shoot']=(avail[:,6:]>0.5)&s['alive'][:,None]
    s['edge']=(s['utypes']!=1)&s['alive']&~s['can_attack']&(s['nearest_en_dist']<=np.where(s['utypes']==2,.88,.76))
    s['visible']=s['vis'].any(axis=0)
    s['enemy_hp']=s['en_vit'].max(axis=0)
    return s

def assignment(old,choice):
    if choice=='inherit':return old
    return GUIDES[choice]

class Route:
    def __init__(self,plan,library):
        self.plan=plan
        self.lib=library
        self.current=None
        self.used={}
        self.ready={}

    def resolve(self,s,ev):
        t=s['step_idx']
        c=self.current
        if c is not None:
            task=self.lib[c['skill']]['task']
            if (not s['alive'][c['lead']] or not s['alive'][c['helpers']].any() or
                    t-c['start']>=task['duration']):
                self.ready[c['skill']]=t+4
                self.current=None
        if self.current is None:
            for l in self.plan['layers']:
                k=l['skill']
                task=self.lib[k]['task']
                if (s['opening_cell'] not in l['cells'] or task['event'] not in ev or
                    t<self.ready.get(k,0) or (l['frequency']=='once' and self.used.get(k))):
                    continue
                i=ev[task['event']]
                mates=helpers(s,i,task['partners'])
                require(len(mates)>0 and i not in mates and s['alive'][i],'invalid assignment')
                self.current=dict(skill=k,use=l['use'],lead=i,helpers=mates,start=t,
                         target=target(s,i,task['target']))
                self.used[k]=self.used.get(k,0)+1
                break
        if self.current is None:return None
        c=self.current
        task=self.lib[c['skill']]['task']
        if c['target']<0 or not s['visible'][c['target']]:
            c['target']=target(s,c['lead'],task['target'])
        second=t-c['start']>=task['duration']//2
        agents=[c['lead']]+[j for j in c['helpers'] if s['alive'][j]]
        if second and task['handover']=='release_helpers':
            agents=agents[:1]
        return dict(c,agents=agents,second=second,age=t-c['start'])

    def assign(self,background,c,obs,avail,last_dir):
        s,ids,r,goals,g,*_=background
        def set_role(i,choice):
            ids[i],r[i],goals[i]=assignment((ids[i],r[i],goals[i]),choice)
        changed=False
        for b in self.plan['background']:
            if s['opening_cell'] in b['cells'] and b['phase'] in ('any',s['phase']):
                for i in np.flatnonzero(s['alive']):
                    set_role(i,b['melee'] if s['utypes'][i]==1 else b['ranged'])
                changed=True
                break
        if c:
            task=self.lib[c['skill']]['task']
            for j in c['agents']:
                mode=task['lead_guide'] if j==c['lead'] else task['helper_guide']
                if c['second'] and task['handover']=='finish':
                    mode='focus'
                set_role(j,mode)
                changed |= mode!='inherit'
        if changed:
            g=compute_agent_goal_features_v9(obs,avail,goals,live_state=s,last_enemy_dir=last_dir)[0]
        return ids,r,g

def transition(s,n,c,act,task):
    """One-step signed joint objective. Track fixed identities, including casualties."""
    lead=c['lead']
    mates=c['helpers']
    group=[lead]+mates
    hp=np.where(s['alive'],s['vit'],0.)
    now=np.where(n['alive'],n['vit'],0.)
    dh=now-hp
    protect=.6*dh[lead]+.4*dh[mates].mean()
    protect-=.3*float((s['alive'][group]&~n['alive'][group]).sum())
    victim=c['target']
    js=[int(act[i])-6 for i in group if act[i]>=6 and s['alive'][i]]
    dmg=0.
    cross=0.
    for j in set(js):
        if s['visible'][j] and n['visible'][j]:
            d=max(0.,s['enemy_hp'][j]-n['enemy_hp'][j])
            dmg+=d*(1.2 if j==victim else .65)
            if js.count(j)>=2:cross+=d
    # Geometry can earn a positive change only from the same surviving members.
    meet=spread=0.
    if n['alive'][group].all():
        def radii(st):
            return np.linalg.norm(st['xy'][mates]-st['xy'][lead],axis=1)
        a,b=radii(s),radii(n)
        meet=(np.clip(a,2.5,12).mean()-np.clip(b,2.5,12).mean())/6.
        spread=(np.minimum(b,2.6).mean()-np.minimum(a,2.6).mean())/2.6
    reentry=dmg if c['second'] and act[lead]>=6 and n['alive'][lead] else 0.
    raw=np.array([protect,dmg,meet,spread,cross,reentry],np.float32)
    wt=task['reward']
    score=float(sum(wt[k]*v for k,v in zip(WEIGHTS,raw))/sum(wt.values()))
    return score,raw
