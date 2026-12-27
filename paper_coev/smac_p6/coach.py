from features import *
from paper_coev.coev_v5.llm_driver import request
import concurrent.futures
MODEL='gpt-6.3-astra'
def obj(**kw):return dict(type='object',properties=kw,required=list(kw),additionalProperties=False)
def seq(v):return dict(type='array',items=v)
text=dict(type='string')
schema=obj(diagnosis=text,prediction=text,invent=seq(obj(name=text,purpose=text,gate=text,features=seq(text),reward=text)),revise=seq(obj(name=text,gate=text,reward=text)))
PROMPT="""Coach a real SMACv2 team at a practice boundary. No tools. Maximize new-map whole-battle wins, not proxies. Two Stalkers (ranged), three Zealots (melee), mirror enemy composition. Horizontal reflection. Two friendly subgroups, either far apart vertically or near. Each unit uses only its own legal local observations at execution. A pretrained recurrent entity transformer plus a library of signed skill features is updated end to end by shared-parameter PPO with native reward. Three additional rounds, 4096 joint steps each. You see fixed greedy dev data from wins and losses up to latest_measured_round. When data are stale make forecasts, never claim unobserved improvements. Identify a valuable missing coordination capability, which stage becomes more reachable, what old skills now do, and how to deploy, modify, or disable them (gate 0). No prescribed skill direction. Make a testable prediction. No obligation to invent if unnecessary.
New features gated at each decision get zero initial coefficients, continuously learned by PPO as tanh(linear of own type, health, shield, x,y) signed residuals to candidate action logits. Invent with unique names and nonempty features. Revise only supplied names, replacing gate and reward, keeping learned weights. Only vary scores BETWEEN legal actions. Sum of gated per-tick rewards clipped to [-1,1] x 0.05 added only during training to that agent, never the performance metric. Prefer 0 to incentives that can be farmed. Use short expressions.
Use Python numeric expressions only, + - * comparisons == != > < >= <=, and or not, parentheses, min(x,y) max(x,y) abs(x) sign(x) where(test,x,y). Booleans numeric. No division, dots, indexing, assignments, loops, helper variables or other functions. Gate is positive for applicability. These are ALL gate variables:
t (zero-based step), prev (last action, -1 initially), hp shield (fractions), x y (0..1, east and north positive, initial home x<0.5), stalker zealot (own flags), friends foes (count of visible allies excluding self and visible enemies), shoot (number of currently legal attack targets), ax ay (visible friends' mean relative x,y), ex ey dist (closest visible enemy relative x,y and distance), relative measurements divided by sight radius, absent group=0. weak minimum hp+shield of legal targets or 3, close minimum legal target distance or 2.
Features must depend on one or more extra action variables, reward may too. a=action id (0 dead,1 stop,2 north,3 south,4 east,5 west,6..10 attack respective enemy), atk (attack flag), dx dy (cardinal unit direction of move or 0), td tx ty th ts ranged melee (target distance, relative x,y, hp, shield, Stalker and Zealot indicators for attack candidates, all zero otherwise). No cooldown or next state fields. Reward evaluated only for actual action, feature values clipped to [-1,1]. Use actual decision variables not prose in expressions.
Dev summaries give compact and wide panels: games,wins,first sight median tick,avg units observing enemies on first sight,number with 2+ simultaneous same-target attack commands before any allied death,avg fraction of attack commands on modal target of that tick,mean length. Examples at selected ticks [tick,alive,seeing,canShoot,attacking,maxSameTarget,totalVitalityTimes10,positionSpreadTimes100,actions of five units]. Training usage per skill: active and distinguishable legal decisions, weight L2 per feature. Be concise, output only JSON.\n"""
def summarize(eps):
    x=[]
    for ep in eps:
        a=np.array(ep['trace'])
        first=np.argmax(a[:,1]>0)
        x.append([1,ep['win'],int(first),int(a[first,1]),int(np.any((a[:,0]==5)&(a[:,4]>=2))),a[:,4].sum()/max(1,a[:,3].sum()),len(a)])
    return [len(x),int(np.sum(x,0)[1]),float(np.median(x,0)[2]),round(np.mean(x,0)[3],2),int(np.sum(x,0)[4]),*np.mean(x,0)[5:].round(3).tolist()]
def packet(row,details):
    pack={}
    for b in (0,1):
        eps=[ep for ep in row['dev'] if ep['wide']==b]
        p=pack[['compact','wide'][b]]=dict(stats=summarize(eps))
        if details:
            p['examples']=[]
            for w in (0,1):
                for ep in [e for e in eps if e['win']==w][:2]:
                    a=np.array(ep['trace'])
                    ix=np.argmax(a[:,1]>0)
                    p['examples'].append(dict(won=w,frames=[[int(i)]+a[i].tolist() for i in sorted(set([0,len(a)-1]+list(range(max(0,ix-2),min(len(a),ix+12),2))+list(range(ix+12,len(a),8))))]))
    if details and 'usage' in row:pack.update(training_usage=row['usage'],weights=row['weights'])
    return pack
def build(s,a,r):
    top=0 if r==1 else 2 if r==3 and a[1]=='1' else int(a[0])
    lib=[];prior=[]
    for t in range(1,r):
        p=read(path(s)/'plans'/(key(a,t)+'.json'))
        lib=extend(lib,p)
        prior.append([p['diagnosis'],p['prediction']])
    return dict(round=r,library=lib,past_hypotheses=prior,latest_measured_round=top,dev=[packet(read(path(s)/(key(a,t)+'.json')),t==top) for t in range(top+1)])
def prompt(data):return PROMPT+json.dumps(data,separators=(',',':'),sort_keys=True)
def accept(data,q):
    out=dict(q,invent=[],revise=[]);bad=[]
    for g in ('revise','invent'):
        for v in q[g]:
            cand=dict(out,**{g:out[g]+[v]})
            try:validate(extend(data['library'],cand))
            except Exception as ex:bad.append([v['name'],str(ex)]);continue
            out=cand
    return out,bad
def ask(s,a,r):
    k=key(a,r)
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
        print(s,k,len(ans['invent']),len(ans['revise']),bad,time.time(),flush=True)
        return
    raise RuntimeError(str(folder))
def jobs():
    d={}
    for r in range(1,4):
        for s in SEEDS:
            for a in ARMS[:-1]:d.setdefault((s,key(a,r)),(s,a,r))
    return list(d.values())
if __name__=='__main__':
    pending=jobs()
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
                if not (path(s)/'plans'/(key(a,r)+'.json')).exists():work.append(pool.submit(ask,s,a,r))
            time.sleep(2)
