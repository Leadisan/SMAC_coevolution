from data2 import *
PLANLIST=[m+str(t) for m in 'swlr' for t in range(2,11)]
CONTEXTS=['all','near','detour','hardwood','hardore','late','early','walled','long']
GOALS=['navigate','aim','acquire','handoff','finish','urgency']
CODES={a:i for i,a in enumerate(SK)}
def compose(key,arm,roundid):
    if roundid==0:return 'base'
    if arm=='full' and roundid==1:return 'open1'
    if arm=='late' and roundid<=3:return 'open'+str(roundid)
    if arm in ['route','need'] and roundid==1:return 'open1'
    return arm+str(roundid)
def decision(s,arm,r):
    if r==0 or arm=='ppo':
        return dict(routes=BASE,blend=0,demands=[])
    parent=load(root(s)/(compose(s,arm,r-1)+'.json'))
    if arm in ['stats','router']:
        probs=np.array(parent['card']['single_gap'])
        i=int(probs.argmax())
        skill=SK[i]
        return dict(routes=parent['best'],blend=60,demands=[] if arm=='router' else [dict(skill=skill,where='all',goal='acquire',due=8,extra=60,weight=150)])
    def take(a):
        return load(root(s)/'plans'/(compose(s,a,r)+'.json'))
    if arm in ['route','need']:
        return dict(**{k:take('full' if ((arm=='need')==(k=='demands')) else 'open')[k] for k in ('demands','blend','routes')})
    return take(arm)

def build_features(x):
    ctx=contexts(x)
    o=abs(x[:,:,:2])
    dist=o.sum(-1)
    wall=(x[:,:,3]>0)&(o.max(-1)>=2)
    return ctx,dist,wall
def intervention(spec,x):
    ctx,dist,wall=build_features(x)
    weights=np.ones((B,4),np.float32)
    bonus=np.zeros((B,4,6),np.float32)
    deadline=np.full((B,4),10,np.int32)
    support=[]
    for demand in spec['demands']:
        i=CODES[demand['skill']]
        flag={'all':ctx>=0,'near':ctx<4,'detour':ctx>=4,'hardwood':(ctx&2)>0,'hardore':(ctx&1)>0,
              'early':dist[:,i]<=3,'late':dist[:,i]>3,'walled':wall[:,i],'long':dist[:,i]>=5}[demand['where']]
        g=GOALS.index(demand['goal'])
        weights[flag,i]=demand['weight']/100.
        bonus[flag,i,g]=demand['extra']/100.*[.5,.3,1.,1.,1.,-.12][g]
        deadline[flag,i]=demand['due']
        support.append(int(flag.sum()))
    return weights,bonus,deadline,support
