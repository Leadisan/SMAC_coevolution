from features import *
from paper_coev.coev_v5.llm_driver import request
import concurrent.futures
MODEL='gpt-6.3-astra'
def obj(**kw):return dict(type='object',properties=kw,required=list(kw),additionalProperties=False)
def seq(v):return dict(type='array',items=v)
text=dict(type='string')
schema=obj(diagnosis=text,prediction=text,invent=seq(obj(name=text,purpose=text,gate=text,features=seq(text),reward=text)),
           route=seq(obj(name=text,scale=text)),priority=seq(obj(when=text,score=text)))
PROMPT="""Coach a real cooperative SMACv2 Protoss team between practice rounds. No tools. Maximize whole battle win rate on fresh layouts, not intermediate events. Both teams have two Stalkers (ranged) and three Zealots (melee). Team starts on the west. A vanguard is isolated at x~0.45 facing two incoming opponents. Four rear allies from the west approach with variable vertical offset and distance. Three additional opponents come from further east. Your decisions must use only a unit's own legal local observations. A pretrained recurrent transformer with a shared policy trains via full-team PPO with native reward for three total rounds, 4096 joint steps per round. Analyze successes and failures. Explore capabilities of your choice. Identify which opportunities have opened and what older cooperation patterns still work. A role or target can change across time. Preserve good behaviors, and be specific about risks. Evidence is noisy. Forecast unseen rounds without claiming measurements.
Your proposal has two independently usable parts. D: invent genuinely useful new learnable skills, no quota. Each must have a unique name, intrinsic applicability gate (state), nonempty list of action-dependent features, and a per-decision training reward (0 allowed). A trainable signed coefficient (tanh of linear combination of own type, hp, shield, position plus constant) multiplies each feature to add to logits. Coefficients start at ZERO, learned by PPO together with backbone and older skills. Each feature clipped [-1,1]. Gated rewards sum, clipped [-1,1], multiplied by 0.05 per step only for PPO. Avoid persistent farmable rewards. Old skill definitions and rewards cannot be edited.
T: a COMPLETE deployment plan consisting of route and priority. Only if library already nonempty. For an empty library leave BOTH arrays empty. Route rescales learned old skill contributions: name must exist in library, scale is a numeric state/action expression clipped [0,2], default 1, 0 silences. Priority grants SOFT preferences for coordination, target arbitration or timing using when (state) and score (candidate action expression). They sum and clip to [-1.25,1.25] logit units. No extra rewards. T replaces any standing_tactics during practice and deployment, restate what you need. All choices use legal masks. Do not assume every suggestion will be adopted. Only the provided library/tactics actually exist.
Use Python numeric expressions only, + - * comparisons == != > < >= <=, and or not, parentheses, min(x,y) max(x,y) abs(x) sign(x) where(test,x,y). Booleans numeric. No division, dots, indexing, assignments, loops, helper variables or other functions. Gate is positive for applicability. These are ALL gate variables:
lead (1 for initial vanguard, derived from own starting x), t (zero-based step), prev (last action, -1 initially), hp shield (fractions), x y (0..1, east and north positive, initial home x<0.5), stalker zealot (own flags), friends foes (count of visible allies excluding self and visible enemies), shoot (number of currently legal attack targets), ax ay (visible friends' mean relative x,y), ex ey dist (closest visible enemy relative x,y and distance), relative measurements divided by sight radius, absent group=0. weak minimum hp+shield of legal targets or 3, close minimum legal target distance or 2.
Features must depend on one or more extra action variables, reward may too. a=action id (0 dead,1 stop,2 north,3 south,4 east,5 west,6..10 attack respective enemy), atk (attack flag), dx dy (cardinal unit direction of move or 0), td tx ty th ts ranged melee (target distance, relative x,y, hp, shield, Stalker and Zealot indicators for attack candidates, all zero otherwise). No cooldown or next state fields. Reward evaluated only for actual action, feature values clipped to [-1,1]. Use actual decision variables not prose in expressions.
Evidence: 16 greedy dev games. Groups by lead type and rear distance. before any allied loss, link means the lead and a teammate got within six tiles, joint means from then on the lead and a teammate issued an attack on one target simultaneously. Neither is necessary to win. Examples [tick,alive,seeing,canShoot,attacking,maxSameTarget,totalVitalityTimes10,spreadTimes100,actions five slots,gapLeadNearest (-1 when unavailable),sameTargetLead,leadAlive,leadHP,leadShield,leadX,leadY,enemiesDeadAfter]. Lead hp/shield/x/y times 100, slot zero-based. Per-skill usage [active,distinguishable legal decisions]. Give a concrete short diagnosis and falsifiable prediction about the upcoming round, not future rounds beyond three. Keep expressions compact, output JSON only.\n"""
def details(e):
    t=np.asarray(e['trace'])
    when=lambda x: int(np.flatnonzero(x)[0]) if x.any() else -1
    link=when((t[:,0]==5)&(t[:,12]>=0)&(t[:,12]<=6))
    joint=when((t[:,0]==5)&(t[:,13]>0)&(np.arange(len(t))>=link))if link>=0 else -1
    death=when(t[:,0]<5)
    return dict(link=link,joint=joint,first_loss=death,enemy_down=when(t[:,19]>0),win=e['win'],ticks=len(t))
def packet(row,samples):
    pack={}
    for role in ('stalker','zealot'):
        for far in (False,True):
            games=[e for e in row['dev']if e['far']==far and e['vanguard']==role]
            m=[details(e)for e in games]
            assert len(games)==4
            sub=pack[role+('_far'if far else '_near')]=dict(games=len(games),wins=sum(e['win']for e in m),
              link=sum(e['link']>=0 for e in m),joint=sum(e['joint']>=0 for e in m),joint_wins=sum(e['win']for e in m if e['joint']>=0),
              lead_dead_by_12=sum(e['trace'][min(len(e['trace'])-1,12)][14]==0 for e in games))
            if samples:
                sub['examples']=[]
                for w in [0,1]:
                    for e in [e for e in games if e['win']==w][:1]:
                        info=details(e)
                        times=sorted(set([0,2,4,6,9,12,16,20,28,40,len(e['trace'])-1]+[info[k]for k in ('link','joint','first_loss','enemy_down')]))
                        sub['examples'].append(dict(**info,slot=e['slot'],trace=[[t]+e['trace'][t] for t in times if 0<=t<len(e['trace'])]))
    if samples and 'usage'in row:pack.update(usage=row['usage'],measured_names=[v['name']for v in row['bank']],weights=row['weights'])
    return pack
def visible(a,r):return 0 if a=='open' else (1 if a=='early'and r==3 else r-1)
def build(s,a,r):
    top=visible(a,r)
    before=read(path(s)/(key(a,r-1)+'.json'))
    return dict(round_to_design=r,library=before['bank'],standing_tactics=before['tactics'],latest_measured_round=top,
          feedback=[packet(read(path(s)/(key(a,t)+'.json')),t==top)for t in range(top+1)])
def prompt(data):return PROMPT+json.dumps(data,separators=(',',':'),sort_keys=True)
def accept(data,q):
    out=dict(q,invent=[],route=[],priority=[]);bad=[]
    for g in ('invent','route','priority'):
        for v in q[g]:
            cand=dict(out,**{g:out[g]+[v]})
            try:
                lib=data['library']
                if g=='invent':validate(extend(lib,dict(invent=cand[g],revise=[])),blank())
                else:
                    if not lib:raise ValueError('empty library')
                    validate(lib,cand)
            except Exception as ex:bad.append([g,v.get('name',''),type(ex).__name__]);continue
            out=cand
    return out,bad
def ask(s,a,r):
    k=node(a,r)
    folder=path(s)/'calls'/k
    data=build(s,a,r)
    for t in range(5):
        f=folder/('try_%02d'%t)
        if (f/'result.json').exists() and read(f/'result.json')['status']=='complete':q=read(f/'response.json')
        elif f.exists():continue
        else:
            try:q=request(prompt(data),schema,f,'codex',MODEL,timeout=990)
            except Exception as e:print(s,k,'transport',type(e).__name__);time.sleep(10);continue
        m=read(f/'result.json')
        assert m['status']=='complete' and m['effort']=='high' and m['model_requested']==MODEL and m['model_reported'] in [None,MODEL]
        ans,bad=accept(data,q)
        save(folder/'accepted.json',dict(attempt=f.name,dropped=bad,receipt=m))
        save(path(s)/'plans'/(k+'.json'),ans)
        print(s,k,len(ans['invent']),len(ans['route']),len(ans['priority']),bad,time.time(),flush=True)
        return
    raise RuntimeError(str(folder))
if __name__=='__main__':
    pending=[(s,a,r)for a,r in calls()for s in SEEDS]
    start=time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=12)as pool:
        work=[]
        while pending or work:
            assert time.time()-start<14400
            for f in work.copy():
                if f.done():f.result();work.remove(f)
            for s,a,r in pending.copy():
                if not (path(s)/(key(a,r-1)+'.json')).exists():continue
                pending.remove((s,a,r))
                if not (path(s)/'plans'/(node(a,r)+'.json')).exists():work.append(pool.submit(ask,s,a,r))
            time.sleep(2)
