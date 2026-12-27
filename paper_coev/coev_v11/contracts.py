"""The reset domain uses only friendly observations. No use of evaluation labels, hidden enemies or weapon timers."""
import numpy as np
from .policy import DIM
from .common import require
CELLS=tuple(a+'_'+b for a in ('wide','tight') for b in ('ranged','melee','giant'))
KEYS=('M','F','R')
MOVE=np.array([[0.,0.],[0.,0.],[0.,2.],[0.,-2.],[2.,0.],[-2.,0.]])
WEIGHTS=('progress','fire','protect','focus','trade')
def canonical(keys):return ''.join(k for k in KEYS if k in keys)
def uniform(keys=''):return {c:canonical(keys) for c in CELLS}
def add(plan,k):return {c:canonical(v+k) for c,v in plan.items()}
def retain(plan,keep):return {c:canonical([k for k in v if k in keep]) for c,v in plan.items()}
def selected(plan):return canonical(''.join(plan.values()))

def classify(xy,ut):
    wide=np.square(xy[:,None]-xy[None,:]).sum(-1).max()>36.
    team='giant' if (ut==2).any() else ('melee' if (ut==1).sum()>=3 else 'ranged')
    return ('wide_' if wide else 'tight_')+team

def roster(ut):
    return ''.join(str(int((ut==i).sum()))+k for i,k in enumerate('szc') if (ut==i).any())

def matches(spec,t,i):
    if i>=6:return True
    team=spec['ally_team']
    ut=np.array([['stalker','zealot','colossus'].index(k) for k in team])
    cell=classify(np.asarray(spec['ally_start_positions']),ut)
    if t['layout']!='both' and not cell.startswith(t['layout']):return False
    if i>=4:return True
    return (roster(ut)==t['roster'] or t['roster']=='mixed' or (t['roster']=='giant' and 2 in ut))

def slots(xy,ut,t):
    # Fixed friendly slots are the goal representation, not movement labels.
    direction=1. if np.median(xy[:,0])<=16 else -1.
    x=sorted(xy[:,0],reverse=direction<0)[{'rear':1,'median':2,'back':0}[t['anchor']]]
    p=np.tile([np.clip(x,2.5,29.5),np.clip(np.median(xy[:,1]),4.,28.)],(len(xy),1))
    for melee in (True,False):
        ids=sorted(np.flatnonzero((ut==1)==melee),key=lambda i:xy[i,1])
        for a,i in enumerate(ids):
            p[i]+=[direction*(1.15 if melee else -.8),(a-(len(ids)-1)*.5)*1.35]
    return p

class Route:
    def __init__(self,plan,library,s):
        self.cell=classify(s['xy'],s['utypes'])
        self.roster=roster(s['utypes'])
        self.keys=plan[self.cell]
        self.tasks={k:library[k]['task'] for k in self.keys}
        self.ready=0
        self.release=None
        self.last=np.zeros(len(s['alive']),int)
        self.used=set()
        self.contact=None
        self.age={}
        self.muster='M' in self.keys and self.cell.startswith('wide')
        self.slots=slots(s['xy'],s['utypes'],self.tasks.get('M',dict(anchor='rear')))
    def assign(self,s):
        t=s['step_idx']
        live=s['alive']
        s['last']=self.last
        s['slots']=self.slots
        s['slotdist']=np.linalg.norm(s['xy']-self.slots,axis=1)
        if self.contact is None and s['enemy_visible']:self.contact=t
        if self.muster:
            q=self.tasks['M']
            d=s['slotdist'][live]
            ready=len(d)>=3 and (d<=3.4).sum()>=min(4,len(d)) and d.max()<=7.
            self.ready=self.ready+1 if ready else 0
            if t>=q['duration'] or len(d)<3 or (ready and (s['can_attack'].sum()>=q['handover'] or self.ready>=q['wait'])):
                self.muster=False
                self.release=t
        groups={}
        if self.muster:
            m=live.copy()
            if self.tasks['M']['release']=='shooters':
                m&=~(s['can_attack']&(s['slotdist']<3.4))
            if m.any():groups['M']=m
        free=live & ~groups.get('M',np.zeros(len(live),bool))
        for k in 'FR':
            if k not in self.tasks:continue
            task=self.tasks[k]
            eligible=free & ((s['utypes']==1) if k=='F' else (s['utypes']!=1))
            if not eligible.any() or not s['enemy_visible']:continue
            if k not in self.age:
                if task['trigger']=='engaged' and not s['can_attack'].any():continue
                if task['trigger']=='pressure' and s['nearest_en_dist'][eligible].min()>.72:continue
                self.age[k]=t
            if t-self.age[k]>=task['duration']:continue
            if task['coverage']=='exposed':eligible&=(s['nearest_en_dist']<=.84)
            if task['coverage']=='ready':eligible&=(s['can_attack']|s['edge'])
            if eligible.any():groups[k]=eligible
        return groups

def features(s,groups,tasks):
    xy=s['xy']
    ut=s['utypes']
    n=len(xy)
    x=np.zeros((n,n+6,DIM),np.float32)
    shoot=s['shoot']
    hp=s['enemy_hp']
    joint=shoot.sum(0)
    last=s['last']
    fire=s['can_attack']
    dst=xy[:,None,:]+MOVE
    z=s['vis']
    # Enemy coordinates reconstructed solely from relative offsets that are currently visible.
    scale=np.where(ut==1,9.,10.)
    pos=xy[:,None,:]+np.stack([s['rx'],s['ry']],-1)*scale[:,None,None]
    enpos=(pos*z[:,:,None]).sum(0)/np.maximum(1,z.sum(0))[:,None]
    ed=np.linalg.norm(xy[:,None,:]-enpos,axis=-1)
    ed[:,~s['visible']]=100.
    close=ed.argmin(1)
    x[:,1,0]=1.
    x[:,2:6,1]=1.
    x[:,6:,2]=1.
    x[:,:6,3:5]=MOVE/2.
    x[np.arange(n),last,5]=1.
    x[:,6:,6]=hp
    x[:,6:,7]=np.minimum(1.,s['dist'])
    x[:,6:,8]=joint/5.
    x[:,6:,9]=s['is_splash']
    x[:,6:,10]=np.array([(last==i+6).sum()/n for i in range(n)])
    x[:,:,11:23]=np.stack([ut==1,ut==2,s['vit'],fire,s['edge'],np.minimum(1.,s['nearest_en_dist']),
        np.full(n,s['live_spread']/12.),np.full(n,s['alive_count']/n),last>=6,np.minimum(1.,s['slotdist']/9.),
        np.full(n,fire.mean()),np.full(n,s['enemy_visible'])],-1)[:,None,:]
    def closer(p):
        d=np.linalg.norm(xy-p,axis=-1)
        return (d[:,None]-np.linalg.norm(dst-p[:,None,:],axis=-1))*.5
    x[:,:6,23]=closer(s['slots'])
    x[:,:6,24]=closer(np.broadcast_to(s['centroid'],xy.shape))
    if s['enemy_visible']:
        x[:,:6,25]=closer(enpos[close])
    x[:,:6,26]=np.minimum(1.,np.linalg.norm(dst-s['slots'][:,None,:],axis=-1)/3.)
    x[:,6:,27]=1.-hp
    # F and R must not receive an extra instruction when M is toggled.
    non_muster=~groups.get("M",np.zeros(n,bool))
    x[non_muster,:,20]=0.
    x[non_muster,:,23]=0.
    x[non_muster,:,26]=0.
    idx=np.arange(n)
    x[idx,6+close,28]=s['enemy_visible']
    s['goal']=np.full(n,-1,int)
    for k,mask in groups.items():
        task=tasks[k]
        if not s['enemy_visible']:continue
        score={'weak':1.-hp,'shared':joint-.3*hp,
               'splash':s['is_splash'].any(0)*2.+joint/5.-.3*hp,'near':-ed}[task['target']]
        score=np.broadcast_to(score,ed.shape)-.01*ed
        target=(score+20.*shoot-200.*(~s['visible'])).argmax(1)
        s['goal'][mask]=target[mask]
        x[mask,6+target[mask],29]=1.
        x[mask,:6,30]=closer(enpos[target])[mask]
        x[mask,:6,31]=np.minimum(1.,np.linalg.norm(dst-enpos[target][:,None,:],axis=-1)/8.)[mask]
    return x

def credit(s,n,active,a,k,q):
    """Immediate role credit. Never assign another unit's target or count disappearance as a kill."""
    ids=np.flatnonzero(active)
    w=q['reward']
    unit=np.zeros(len(a))
    got=(a>=6)
    idx=np.maximum(0,a-6)
    goal=s['goal']
    valid=(s['visible']&n['visible'])
    loss=np.maximum(0.,s['enemy_hp']-n['enemy_hp'])*valid
    fire=got.astype(float)
    hit=got*(goal==idx)
    costs=(s['vit']-np.where(n['alive'],n['vit'],0.)).clip(0.,1.)+.35*(s['alive']&~n['alive'])
    if k=='M':
        after=np.linalg.norm(n['xy']-s['slots'],axis=-1)
        progress=np.where(n['alive'],(s['slotdist']-after).clip(-2.,2.)*.5,-1.)
        progress+=.18*(after<=1.45)*n['alive']
        fire=fire*np.where(s['slotdist']<3.4,1.,.45)
    else:
        # Advance to a visible opponent or create space after an attack command.
        old=np.minimum(1.,s['nearest_en_dist'])
        new=np.minimum(1.,n['nearest'])
        progress=np.where(n['alive']&(old<1.)&(new<1.),(old-new)*3.,0.)
        if k=='R':progress*=np.where((s['last']>=6)&(old<.57),-1.,0.)
        else:progress*=~s['can_attack']
    trade=got*loss[idx]
    unit[ids]=(w['progress']*progress[ids]+.50*w['fire']*fire[ids]+.30*w['focus']*hit[ids]
        +w['trade']*trade[ids]*2.-w['protect']*costs[ids]*2.)/8.
    return unit.clip(-1.5,1.5)
