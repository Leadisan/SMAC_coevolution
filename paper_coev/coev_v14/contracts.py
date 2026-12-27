"""Typed option programs. No generated code, role vocabulary or fixed phase order."""
import numpy as np
import operator
from . import routing
from .common import require
from .policy import DIM
from paper_coev.coev_v11.contracts import roster,classify,MOVE,Route as NativeOpening

KEYS='123'
OBS=('t','diameter','stalkers','zealots','giants','alive','radius','exposed','shooters','joint','minhp',
     'seen','splash','weak','contact_age','type','hp','danger','ready','edge','last_attack','alone','offset',
     'nearest_ally','previous','age','slotdist','has_shot','attack_age','attacked_by_peers','recent_loss','warm',
     'team_vit','enemy_vit','visible_share','duo_lead','duo_cover','pair_gap','secondary_gap','primary_vit','lead_vit',
     'peers1','peers2','since1','since2','shared_peers','peer_loss')
ANCHORS=('center','initial','rear','back','median','forward','isolated','hurt','threatened','healthy',
         'nearest_friend','attackers','goal','nearest_enemy','away','outward','hold')
TARGETS=('shared','weak','splash','near','threat','consensus','paired','none')
CREDIT=('approach','close','separate','cohere','spacing','protect','allies','trade','focus','opportunity','joint')
METRICS=('cohesion','survival','protection','readiness','focus','spacing','trade')
OPS={'<':operator.lt,'<=':operator.le,'=':operator.eq,'>=':operator.ge,'>':operator.gt,'!=':operator.ne}
def selected(plan):return ''.join(k for k in KEYS if any(r['skill']==k for r in plan))
def retain(plan,keep):return [q for q in plan if q['skill'] in keep]
def executable(task):return {k:task[k] for k in ('sample','rules','reward')}
def overlay(plan,k,task):
    return [dict(q,skill=k) for q in task['rules']]+plan

def matches(spec,t,i):
    if i>=6:return True
    z=t['sample']
    team=spec['ally_team']
    xy=np.asarray(spec['ally_start_positions'])
    wide=np.square(xy[:,None]-xy[None,:]).sum(-1).max()>36.
    if z['layout']!='any' and wide!=(z['layout']=='wide'):return False
    if i>=4:return True
    return all(z[k]<0 or team.count(k)==z[k] for k in ('zealot','stalker','colossus'))

def validate_task(t):
    counts=[t['sample'][k] for k in ('zealot','stalker','colossus')]
    require(sum(max(v,0) for v in counts)<=5 and (-1 in counts or sum(counts)==5),'impossible roster counts: sum must be 5, use -1 for unrestricted')
    validate_rules(t['rules'])

def validate_rules(rules):
    for q in rules:
        for test in q['when']+q['until']:
            require(test['x'] in OBS and test['op'] in OPS,'invalid condition')
        require(q['rank'] in OBS and q['anchor'] in ANCHORS and q['target'] in TARGETS,'unknown routing primitive')

def test_all(values,conditions,empty):
    if not conditions:return np.full(5,empty,bool)
    ok=np.ones(5,bool)
    for c in conditions:ok&=OPS[c['op']](values[c['x']],c['v'])
    return ok

def relations(s):
    """Public, dynamic alternatives to historical cooldown-based binding."""
    lead=np.zeros(5,bool)
    cover=np.zeros(5,bool)
    info=dict(duo_lead=lead,duo_cover=cover,pair_gap=100.,secondary_gap=100.,
              primary_vit=-1.,lead_vit=-1.)
    count=s['shoot'].sum(0)
    possible=np.flatnonzero((count>=2)&s['visible'])
    s['pair_target']=-1
    if not len(possible):return info
    target=int(possible[np.argmin(s['enemy_hp'][possible]/count[possible])])
    s['pair_target']=target
    xy=s['xy']
    foe=s['enemy_positions'] if 'enemy_positions' in s else visible_xy(s).round(2)
    ids=np.flatnonzero(s['shoot'][:,target] & s['alive'])
    if len(ids)<2:return info
    ix=np.argsort(np.linalg.norm(xy[ids]-foe[target],axis=-1),kind='stable')
    a,b=ids[ix[:2]]
    if s['vit'][a]>s['vit'][b]:a,b=b,a
    lead[a]=True
    cover[b]=True
    info.update(pair_gap=float(np.linalg.norm(xy[a]-xy[b])),primary_vit=float(s['enemy_hp'][target]),
                lead_vit=float(s['vit'][a]))
    spare=np.flatnonzero(s['alive'] & ~lead & ~cover)
    other=np.flatnonzero(s['visible'] & (np.arange(5)!=target))
    if len(spare) and len(other):
        info['secondary_gap']=float(np.linalg.norm(xy[spare,None,:]-foe[other],axis=-1).min())
    return info

class Route:
    def __init__(self,plan,library,s):
        self.program=plan
        self.tasks={k:library[k]['task'] for k in selected(plan)}
        self.routers={k:entry['router'] for k,entry in library.items() if 'router' in entry}
        require(all(k in ('2','3') and routing.validate(tree) for k,tree in self.routers.items()),
                'only newly trained actors may have a fitted router')
        self.decisions={}
        source=library.get('1',{}).get('legacy')
        self.opening=NativeOpening(source['plan'],{'M':source},s) if source else None
        xy=s['xy']
        ut=s['utypes']
        self.cell=classify(xy,ut)
        self.roster=roster(ut)
        self.start=xy.copy()
        self.direction=1. if np.median(xy[:,0])<=16 else -1.
        self.initial=dict(diameter=float(np.sqrt(np.square(xy[:,None]-xy[None,:]).sum(-1).max())),
            stalkers=int((ut==0).sum()),zealots=int((ut==1).sum()),giants=int((ut==2).sum()))
        self.fixed={}
        order=sorted(xy[:,0],reverse=self.direction<0)
        for name,rank in [('rear',1),('back',0),('median',2),('forward',4)]:
            p=np.tile([np.clip(order[rank],2.5,29.5),np.clip(np.median(xy[:,1]),4.,28.)],(5,1))
            for melee in (True,False):
                ids=sorted(np.flatnonzero((ut==1)==melee),key=lambda i:xy[i,1])
                for a,i in enumerate(ids):
                    p[i]+=[self.direction*(1.15 if melee else -.8),(a-(len(ids)-1)*.5)*1.35]
            self.fixed[name]=p
        self.last=np.zeros(5,int)
        self.prev=np.zeros(5,int)
        self.prev_hp=s['vit'].copy()
        self.contact=None
        self.attack_age=np.full(5,999,int)
        self.attack_target=np.full(5,-1,int)
        self.since={1:999,2:999}
        self.used=np.zeros((len(plan),5),int)
        self.finished=np.zeros_like(self.used,bool)
        self.latched=np.zeros_like(self.used,bool)
    def assign(self,s):
        t=s['step_idx']
        live=s['alive']
        xy=s['xy']
        s['last']=self.last
        s['meta']=dict(opportunities=[])
        if not self.program:return {}
        # Query the historical assignment against the actual public state, even if
        # a later deployment gives ownership to another skill or omits skill 1.
        warm=np.zeros(5,bool)
        if self.opening is not None:
            self.opening.last=self.last
            warm=self.opening.assign(s.copy()).get('M',warm)
        if s['enemy_visible'] and self.contact is None:self.contact=t
        self.attack_age=np.where(self.last>=6,1,self.attack_age+1).clip(max=999)
        self.attack_target=np.where(self.last>=6,self.last-6,self.attack_target)
        d=np.linalg.norm(xy[:,None]-xy[None,:],axis=-1)
        d[:,~live]=99.
        np.fill_diagonal(d,99.)
        gap=d.min(1)
        pressure=s['nearest_en_dist']
        ready=s['can_attack']
        pos=np.linalg.norm(xy-s['centroid'],axis=-1)
        hp=s['vit']
        ally_ids=np.where(live)[0]
        if not len(ally_ids):return {}
        count=np.bincount(self.last,minlength=11)[6:]
        members=s['shoot']@count
        team_vit=float(hp[live].sum())
        enemy_vit=float(s['enemy_hp'][s['visible']].sum(dtype=np.float64))
        visible_share=enemy_vit/(team_vit+enemy_vit) if enemy_vit>0. else 0.
        values=dict(self.initial,t=t,alive=len(ally_ids),radius=s['live_spread'],exposed=int(((pressure<.5)&live&(s['utypes']!=1)).sum()),
            team_vit=team_vit,enemy_vit=enemy_vit,visible_share=visible_share,
            shooters=int(ready.sum()),joint=int(s['shoot'].sum(0).max()),minhp=float(hp[live].min()),seen=int(s['visible'].sum()),
            splash=int(s['enemy_splash_visible']),weak=int(np.any(s['visible'] & (s['enemy_hp']<=.4))),contact_age=t-self.contact if self.contact is not None else -1,
            type=s['utypes'],hp=hp,danger=pressure,ready=ready,edge=s['edge'],last_attack=self.last>=6,alone=gap>=4.,
            offset=pos,nearest_ally=gap,previous=self.prev,has_shot=self.attack_age<999,attack_age=self.attack_age,
            attacked_by_peers=members,recent_loss=np.maximum(self.prev_hp-hp,0.),warm=warm)
        values.update(relations(s))
        # Recompute ownership on every policy's own history, including during
        # fixed-trajectory feasibility replay. Previous commands are public.
        for role in self.since:
            prev=self.prev==role
            self.since[role]=1 if prev.any() else min(999,self.since[role]+1)
            values['since'+str(role)]=self.since[role]
            peers=live & prev
            values['peers'+str(role)]=int(peers.sum())-peers.astype(int)
        shared=(s['shoot'] @ s['shoot'].T)>0
        shared &= live[:,None] & live[None,:]
        np.fill_diagonal(shared,False)
        values['shared_peers']=shared.sum(1)
        values['peer_loss']=np.where(shared,values['recent_loss'][None,:],0.).max(1)
        s['shared']=shared
        s['recent_loss']=values['recent_loss']
        s['peer_loss']=values['peer_loss']
        s['last_target']=self.attack_target
        self.prev_hp=hp.copy()
        s['age_since_attack']=self.attack_age
        s['previous']=self.prev
        s['spacing']=gap
        s['activated_age']=np.zeros(5)
        s['controls']=[]
        s['fixed']=self.fixed
        s['initial']=self.start
        s['friend']=d.argmin(1)
        assigned=np.zeros(5,int)
        groups={}
        for i,q in enumerate(self.program):
            k=q['skill']
            age=self.used[i]
            values['age']=age
            values['slotdist']=np.linalg.norm(xy-self.fixed.get(q['anchor'],self.fixed['rear']),axis=1)
            start=test_all(values,q['when'],True)
            end=test_all(values,q['until'],False)
            current=age>0
            if q['once']:self.finished[i]|=current & (end | (~start & (not q['latch'])))
            self.latched[i]&=~end
            active=start | (self.latched[i] & q['latch'])
            eligible=live & ~self.finished[i] & (age<q['duration']) & active & ~end
            if not eligible.any():continue
            if k not in s['meta']['opportunities']:s['meta']['opportunities'].append(k)
            ids=np.flatnonzero(eligible & (assigned==0))
            if not len(ids):continue
            mode='direct'
            if k in self.routers:
                if k not in self.decisions:
                    f=routing.observation(values,ids)
                    mode=routing.choose(self.routers[k],f)
                    self.decisions[k]=(mode,t)
                    s['meta'].setdefault('routing',{})[k]=dict(features=f,mode=mode,at=int(t))
                mode,at=self.decisions[k]
                if mode=='skip' or (mode in ('delay','delay_single') and t-at<3):
                    continue
                if mode=='focus':
                    q=dict(q,target='consensus' if q['target']=='weak' else 'weak')
            if mode in ('single','delay_single'):
                # Preserve rule priority. Within the first unblocked rule use
                # nearest threat, then original rank, then stable slot order.
                if k in groups:continue
                rank=np.broadcast_to(values[q['rank']],(5,)).astype(float)
                order=np.lexsort((rank[ids]*(-1 if q['high'] else 1),pressure[ids]))
                ids=ids[order[:1]]
            elif len(ids)>q['limit']:
                rank=np.broadcast_to(values[q['rank']],(5,)).astype(float)
                ids=ids[np.argsort(rank[ids]*(-1 if q['high'] else 1),kind='stable')[:int(q['limit'])]]
            assigned[ids]=int(k)
            s['activated_age'][ids]=age[ids]
            age[ids]+=1
            self.latched[i,ids]=True
            s['controls'].append((ids,q))
            groups.setdefault(k,np.zeros(5,bool))[ids]=True
        self.prev=assigned
        return groups

def visible_xy(s):
    points=s['xy'][:,None,:]+np.stack([s['rx'],s['ry']],-1)*np.where(s['utypes']==1,9.,10.)[:,None,None]
    seen=s['vis']
    return (points*seen[:,:,None]).sum(0)/np.maximum(1,seen.sum(0))[:,None]

def objectives(s):
    xy=s['xy']
    live=s['alive']
    en=visible_xy(s)
    s['visible_xy']=en
    ed=np.linalg.norm(xy[:,None,:]-en,axis=-1)
    ed[:,~s['visible']]=100.
    nearest=ed.argmin(1)
    center=s['centroid']
    anchor=xy.copy()
    goal=np.full(5,-1,int)
    ally=np.flatnonzero(live)
    hurt=ally[s['vit'][ally].argmin()]
    threat=ally[s['nearest_en_dist'][ally].argmin()]
    joint=s['shoot'].sum(0)
    hp=s['enemy_hp']
    old=np.bincount(s['last'],minlength=11)[6:]
    for ids,q in s['controls']:
        a=q['anchor']
        mode=q['target']
        if s['enemy_visible'] and mode!='none':
            score={'paired':5.*(np.arange(5)==s.get('pair_target',-1))+joint/5.-.3*hp,'weak':-hp,'shared':joint-.3*hp,'splash':s['is_splash'].any(0)*3+joint/5.-.3*hp,
                   'near':-ed,'threat':-ed[threat],'consensus':old+.1*joint-.07*hp}[mode]
            score=score-.01*ed+20.*s['shoot']-200.*(~s['visible'])
            goal[ids]=score.argmax(1)[ids]
        if a in s['fixed']:p=s['fixed'][a][ids]
        elif a=='initial':p=s['initial'][ids]
        elif a=='center':p=center
        elif a=='isolated':p=xy[ally[s['spacing'][ally].argmax()]]
        elif a=='hurt':p=xy[hurt]
        elif a=='healthy':p=xy[ally[s['vit'][ally].argmax()]]
        elif a=='threatened':p=xy[threat]
        elif a=='nearest_friend' and len(ally)>1:p=xy[s['friend'][ids]]
        elif a=='attackers' and s['can_attack'].any():p=xy[s['can_attack']].mean(0)
        elif a=='outward':p=2*xy[ids]-center
        elif a=='hold':p=xy[ids]
        elif a=='away' and s['enemy_visible']:p=2*xy[ids]-en[nearest[ids]]
        elif a in ('goal','nearest_enemy') and s['enemy_visible']:
            p=en[np.where((goal[ids]>=0)&(a=='goal'),goal[ids],nearest[ids])]
        else:p=center
        anchor[ids]=p
    s['anchor']=anchor
    s['goal']=goal
    s['nearxy']=en[nearest]
    s['meta']['targets']=goal.tolist()
    return nearest,en,joint,old

def features(s,groups,tasks):
    near,en,joint,old=objectives(s)
    xy=s['xy']
    ut=s['utypes']
    x=np.zeros((5,11,DIM),np.float32)
    ids=np.arange(5)
    x[:,1,0]=1.
    x[:,2:6,1]=1.
    x[:,6:,2]=1.
    x[:,:6,3:5]=MOVE/2.
    x[ids,s['last'],5]=1.
    x[:,6:,6]=s['enemy_hp']
    x[:,6:,7]=np.minimum(1.,s['dist'])
    x[:,6:,8]=joint/5.
    x[:,6:,9]=s['is_splash']
    x[:,6:,10]=old/5.
    delta=np.linalg.norm(xy-s['anchor'],axis=1)
    x[:,:,11:23]=np.stack([ut==1,ut==2,s['vit'],s['can_attack'],s['edge'],np.minimum(1.,s['nearest_en_dist']),
        np.full(5,s['live_spread']/12.),np.full(5,s['alive_count']/5),s['last']>=6,np.minimum(1.,delta/9.),
        np.full(5,s['can_attack'].mean()),np.full(5,s['enemy_visible'])],-1)[:,None,:]
    dst=xy[:,None,:]+MOVE
    def closer(p):
        d=np.linalg.norm(xy-p,axis=-1)
        return (d[:,None]-np.linalg.norm(dst-p[:,None,:],axis=-1))*.5
    x[:,:6,23]=closer(s['anchor'])
    x[:,:6,24]=closer(np.broadcast_to(s['centroid'],xy.shape))
    x[:,:6,26]=np.minimum(1.,np.linalg.norm(dst-s['anchor'][:,None,:],axis=-1)/3.)
    x[:,6:,27]=1.-s['enemy_hp']
    if s['enemy_visible']:
        x[:,:6,25]=closer(s['nearxy'])
        x[ids,6+near,28]=1.
        ok=s['goal']>=0
        x[ids[ok],6+s['goal'][ok],29]=1.
        p=en[s['goal']]
        x[ok,:6,30]=closer(p)[ok]
        x[ok,:6,31]=np.minimum(1.,np.linalg.norm(dst-p[:,None,:],axis=-1)/8.)[ok]
    x[:,:,32:39]=np.stack([np.minimum(1.,s['age_since_attack']/6.),s['previous']>0,np.minimum(1.,s['spacing']/6.),
        np.minimum(1.,s['activated_age']/12.),np.full(5,min(1.,s['step_idx']/50.)),
        np.full(5,joint.max()/5.),np.full(5,int(s['enemy_splash_visible']))],-1)[:,None,:]
    if s['alive_count']>=2:x[:,:6,39]=closer(xy[s['friend']])
    _public_history(x,s,en,closer)
    return x

def _public_history(x,s,en,closer):
    """Channels 40..63 summarize actual decisions up to this point.

    No simultaneously sampled actions, private combat timers or hidden-unit
    positions enter this representation. A past command need not have fired.
    """
    previous=s['previous']
    age=s['age_since_attack']
    recency=np.where(age==999,0.,1./age)
    loss=s['recent_loss']
    friend=s['friend']
    shared=s['shared']
    # Self and nearest living ally. A missing ally or base role has no role bit.
    x[:,:,40]=recency[:,None]
    x[:,:,41]=loss[:,None]
    roles=previous[:,None]==np.arange(1,4)
    x[:,:,42:45]=roles[:,None,:]
    if s['alive_count']>=2:
        x[:,:,45:48]=roles[friend,None,:]
        x[:,:,48]=recency[friend,None]
        x[:,:,49]=loss[friend,None]
    x[:,:,50]=shared.sum(1)[:,None]/4.
    x[:,:,51]=s['peer_loss'][:,None]
    if not s['enemy_visible']:
        return
    # Relative motion toward the shared-shot ally closest to a visible
    # threat, the last commanded target, or the nearest current enemy.
    threat=np.where(shared,s['nearest_en_dist'][None,:],np.inf).argmin(1)
    x[:,:6,52]=closer(s['xy'][threat])*shared.any(1)[:,None]
    last=s['last_target']
    known=(last>=0) & s['visible'][last]
    x[:,:6,53]=closer(en[last])*(known*recency)[:,None]
    x[:,:6,54]=x[:,:6,25]*loss[:,None]
    x[:,:6,55]=x[:,:6,25]*recency[:,None]

    # One row per actor and candidate enemy. Exclude the actor itself and
    # all dead peers from every aggregate. Mask targets outside team vision.
    enemies=np.arange(5)
    same=(last[:,None]==enemies) & known[:,None]
    x[:,6:,56]=same
    x[:,6:,57]=same*recency[:,None]
    peers=~np.eye(5,dtype=bool) & s['alive'][None,:]
    attack=(s['last'][:,None]==6+enemies) & s['visible'][None,:]
    x[:,6:,58]=(peers.astype(int) @ attack)/4.
    eligible=peers[:,:,None] & s['shoot'][None,:,:] & s['visible'][None,None,:]
    x[:,6:,59]=np.where(eligible,s['vit'][None,:,None],1.).min(1)*eligible.any(1)
    x[:,6:,60]=np.where(eligible,loss[None,:,None],0.).max(1)
    same_goal=s['goal'][:,None]==enemies
    x[:,6:,61]=(eligible & same_goal[None,:,:]).sum(1)/4.
    for role in (1,2):
        x[:,6:,61+role]=(eligible & (previous==role)[None,:,None]).sum(1)/4.

def credit(s,n,active,a,k,q):
    """Potential changes and losses. No positive command-only or disappearance term."""
    w=q['reward']
    alive=n['alive']
    vitloss=(s['vit']-np.where(alive,n['vit'],0.)).clip(0.,1.)+.35*(s['alive']&~alive)
    def toward(p):
        d=np.linalg.norm(s['xy']-p,axis=1)
        nxt=np.linalg.norm(n['xy']-p,axis=1)
        return np.where(alive,(d-nxt).clip(-2.,2.)*.5,-1.)
    approach=toward(s['anchor'])
    close=toward(s['nearxy'])*s['enemy_visible']*alive
    enemy_loss=(s['enemy_hp']-n['enemy_hp']).clip(0.,1.)*(s['visible']&n['visible'])
    # Split each observed enemy loss at most once over all agents commanding that enemy.
    on=a>=6
    idx=np.maximum(0,a-6)
    assigned=np.bincount(idx[on],minlength=5)
    loss=on*enemy_loss[idx]/np.maximum(1,assigned[idx])
    own=np.where(s['alive'],vitloss,0.)
    val=w['approach']*approach+w['close']*close-w['separate']*close+w['cohere']*toward(s['centroid'])
    if s['alive_count']>=2:val-=w['spacing']*toward(s['xy'][s['friend']])*alive
    val-=2*w['protect']*own+w['allies']*(own.sum()-own)
    val+=2*loss*(w['trade']+w['focus']*(s['goal']==idx))
    if w['opportunity'] or w['joint']:
        new=n['shoot']
        val+=w['opportunity']*(new.any(1).astype(float)-s['can_attack'])
        val+=w['joint']*(int(new.sum(0).max())-int(s['shoot'].sum(0).max()))/5.
    return np.where(active,(val/8.).clip(-1.5,1.5),0.)

