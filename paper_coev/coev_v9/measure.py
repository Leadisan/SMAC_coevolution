"""Admission uses only local behavior in a separate panel. Deployment uses paired team outcomes."""
import base64
import json
import zlib
from collections import Counter
import numpy as np
from .feedback import TracingScheduler
from .primitives_v9 import extract_live_team_state_v9
from .scheduler_v9 import rule_matches_live_state_v9, resolve_group_assignments_v9
from .skill_tasks_v9 import task_to_trial_rule_v9, per_enemy_visibility_and_vitality
from .stage1 import assert_paired, require, digest

# Each row represents a legal observation at a decision, before the action is chosen.
FIELDS=('opening_cell','phase','live_spread','alive_count','enemy_splash_visible','min_ally_spacing',
        'low_hp_enemy_visible','isolated_ally_id','pressured_ranged_cands','alive','xy','vit','utypes','can_attack')
ARRAYS=FIELDS[-5:]

def encode(rows):
    raw=json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False,separators=(',',':')).encode()
    return base64.b64encode(zlib.compress(raw,2)).decode()

def decode(data):
    for row in json.loads(zlib.decompress(base64.b64decode(data))):
        st=dict(zip(FIELDS,row,strict=True))
        for k in ARRAYS:
            st[k]=np.asarray(st[k])
        yield st

def members(rule,st):
    ok,pr=rule_matches_live_state_v9(rule['when'],st)
    if not ok:
        return [],[]
    groups=[dict(a,skill_id=str(i)) for i,a in enumerate(rule['assignments'])]
    ids=resolve_group_assignments_v9(dict(rule,assignments=groups),
            dict(skill_id='-',role='primary',goal_mode='weakest_enemy'),st,pr)[0]
    return [i for i,a in enumerate(ids) if a=='0'],[i for i,a in enumerate(ids) if a=='1']

def opportunities(task,ev):
    rule=task_to_trial_rule_v9('prospective',task)
    count=paired=0
    for e in ev['episodes']:
        hit=both=False
        for st in decode(e['planner_telemetry']['eligibility']):
            primary,support=members(rule,st)
            if primary:
                hit=True
                if support:
                    both=True
                    break
                if task['partner_group']=='none':
                    break
        count+=hit
        paired+=both
    return dict(sampled_episodes_with_primary=count,with_partner=paired,n=ev['n'])

def feasible(task,ev):
    n=opportunities(task,ev)
    return n['sampled_episodes_with_primary']>=8 and (task['partner_group']=='none' or n['with_partner']>=3)

def fixed_distance(st,ids):
    xy=st['xy'][ids]
    if len(xy)<2:
        return 0.
    return float(np.linalg.norm(xy[:,None,:]-xy[None,:,:],axis=-1).max())

class Window:
    """First eligible entry. Never drop a casualty from the original roster."""
    def __init__(self,st,task,primary,partner):
        self.start=st
        self.primary,self.partner=primary,partner
        self.kind=task['behavior_archetype']
        self.roster=np.flatnonzero(st['alive']).tolist()
        self.moved=set()
        self.attacked=set()
        self.returned=set()
        self.targets=set()
        self.damage=False
        self.prev_vis=None
        self.t=0
        self.final=None
        self.multi=False
        self.last=st
        self.entry=digest([st['step_idx'],primary,partner,st['xy'].tolist(),st['vit'].tolist()])

    def actions(self,actions):
        if self.final is not None:
            return
        for i in self.primary:
            a=int(actions[i])
            if a in (2,3,4,5):
                self.moved.add(i)
            if a>=6:
                self.targets.add(a-6)
                self.attacked.add(i)
                if i in self.moved:
                    self.returned.add(i)
        self.t+=1

    def observe(self,st,obs,terminal=False):
        if self.final is not None:
            return
        vis,vit=per_enemy_visibility_and_vitality(obs)
        if self.prev_vis is not None:
            before,hp=self.prev_vis
            self.damage |= any(bool(before[j] and vis[j] and hp[j]-vit[j]>.005) for j in self.targets)
            self.multi |= int(np.sum((self.last['vit']-st['vit'])>.03))>=2
        self.prev_vis=(vis,vit)
        self.last=st
        if self.t<8 and not terminal:
            return
        a=self.start
        ids=self.primary
        live=st['alive']
        survived=bool(np.all(live[ids]))
        intact=bool(np.all(live[self.roster]))
        if self.kind=='regroup_and_form':
            met=intact and fixed_distance(st,self.roster)<=fixed_distance(a,self.roster)-.75
        elif self.kind=='isolated_ally_rescue':
            i=a['isolated_ally_id']
            others=[j for j in self.roster if j!=i and live[j]]
            met=i is not None and live[i] and any(np.linalg.norm(st['xy'][j]-st['xy'][i])<4.0 for j in others)
        elif self.kind=='antisplash_spread':
            met=intact and st['min_ally_spacing']>=min(2.4,a['min_ally_spacing']+.25) and not self.multi
        elif self.kind=='peel_and_cover_retreat':
            met=all(st['vit'][i]>=a['vit'][i]-.10 for i in ids) and bool(self.moved)
        elif self.kind=='frontline_screen_division':
            met=any(st['nearest_en_dist'][i]<=.35 for i in ids) and bool(self.attacked)
        elif self.kind=='cooldown_kite_tempo':
            met=bool(self.returned)
        else:
            require(self.kind in ('focus_burst','pursuit_and_hold'),'missing local verifier')
            met=self.damage and bool(self.attacked)
        self.final=dict(t0=a['step_idx'],entry=self.entry,primary=ids,partners=self.partner,steps=self.t,
                        success=bool(met and survived),primary_survived=survived,
                        deaths=len(self.roster)-int(np.sum(live[self.roster])),visible_damage=bool(self.damage),
                        partner_deaths=sum(not live[i] for i in self.partner),attacking_primary=len(self.attacked))

class DiagnosticRunner(TracingScheduler):
    def __init__(self,*args,task=None,eligibility=False,**kwargs):
        self.task=task
        self.rule=task_to_trial_rule_v9('probe',task) if task else None
        self.keep=eligibility
        self.snapshots={}
        self.windows={}
        super().__init__(*args,**kwargs)

    def reset_env(self,w,obs=None,avail=None):
        self.snapshots[w]=[]
        self.windows[w]=None
        super().reset_env(w,obs,avail)

    def plan_step_assignments(self,w,obs,avail):
        out=super().plan_step_assignments(w,obs,avail)
        st=out[0]
        if self.keep and st['step_idx']%3==0:
            self.snapshots[w].append([st[k] for k in FIELDS])
        if self.task:
            if self.windows[w] is None:
                p,q=members(self.rule,st)
                if p:
                    self.windows[w]=Window(st,self.task,p,q)
            if self.windows[w]:
                self.windows[w].observe(st,obs)
        return out

    def act(self,obs_batch,avail_batch,env_indices,deterministic=True):
        actions=super().act(obs_batch,avail_batch,env_indices,deterministic)
        for w,row in zip(env_indices,actions):
            if self.windows[w]:
                self.windows[w].actions(row)
        return actions

    def on_terminal(self,env_idx,obs,avail=None):
        w=int(env_idx)
        window=self.windows[w]
        if window and window.final is None:
            st=extract_live_team_state_v9(obs,avail,step_idx=self.step_idx[w],
                    first_contact_step=self.first_contact_step[w],opening_cell=self.opening_cell[w])
            window.observe(st,obs,terminal=True)
        super().on_terminal(w,obs,avail)

    def get_env_telemetry(self,env_idx):
        out=super().get_env_telemetry(env_idx)
        if self.keep:
            out['eligibility']=encode(self.snapshots[env_idx])
        if self.task:
            window=self.windows[env_idx]
            out['local']=window.final if window else None
        return out

def admission(trial,parent,sid):
    assert_paired(trial,parent)
    counts=Counter()
    for x,y in zip(trial['episodes'],parent['episodes']):
        a,b=x['planner_telemetry'],y['planner_telemetry']
        i,j=a['local'],b['local']
        require(bool(a['skill_step_counts'].get(sid))==bool(i),'probe execution mismatch')
        if not i and not j:
            require(a['actions_sha256']==b['actions_sha256'],'inactive probe changed actions')
            continue
        require(i and j and i['entry']==j['entry'],'trigger changed prior to substitution')
        counts['eligible']+=1
        counts['with_partner']+=int(bool(i['partners']))
        counts['success']+=i['success']
        counts['parent_success']+=j['success']
        counts['local_saved']+=int(i['success'] and not j['success'])
        counts['local_lost']+=int(j['success'] and not i['success'])
        counts['changed']+=int(a['actions_sha256']!=b['actions_sha256'])
        counts['deaths']+=i['deaths']
        counts['parent_deaths']+=j['deaths']
        counts['partner_deaths']+=i['partner_deaths']
    ok=counts['eligible']>=5 and counts['success']>=max(2,.20*counts['eligible']) and counts['changed']>=1
    return dict(n=trial['n'],admitted=bool(ok),**{k:counts[k] for k in ('eligible','success','parent_success',
                'changed','with_partner','local_saved','local_lost','deaths','parent_deaths','partner_deaths')})
