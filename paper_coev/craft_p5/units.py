"""Secondary individual-skill and new training draw experiment. No access to other trial outcomes."""
from choices import *
import time
def pool(s):
    assert s in PAIRS
    h={}
    for i in [s,s+100]:
        for skill in decision(i,'open',1,[])['invent']:
            descriptor={k:skill[k] for k in ('gate','features','reward')}
            entry=h.setdefault(digest(descriptor),dict(bank=[skill],sources=[]))
            entry['sources'].append([i,skill['name']])
    libs=list(h.values())+[dict(bank=[],sources=[])]
    np.random.default_rng(s*59).shuffle(libs)
    return {f'U{i:02d}':row for i,row in enumerate(libs)}
def unit_data(s):
    from upper4 import initial_data,order
    lib=pool(s)
    options={k:[{f:x[f] for f in ('gate','features','reward')} for x in v['bank']]for k,v in lib.items()}
    return dict(teams=initial_data(s),options=options),{j0:{k:score(j0,v['bank'])for k,v in lib.items()} for j0 in order(s)}
TASK="""Independent individual-skill assay. Two teams with identical warrior and forager weights face matched layouts, and only the learned miner policy differs. Here options are SINGLE separate skills available to the warrior and/or forager, not cumulative bundles. [] is PPO with no extra skill. For 3 PPO batches holding the miner frozen, pick the ONE option expected to maximize native greedy sword completion for A, and likewise for B. Separately choose the single common option that you would pick if required to use the same one for BOTH to maximize their mean. Each of A, B and common must be an exact option ID, e.g. U01, with no other characters. Report your reasoning from trajectories and a falsifiable prediction about any switch. You may select the same if warranted. Be concise. No trials are available."""
def select(s):
    from upper4 import order,obj,text,submit
    while not (root(s)/'plans/open1.json').exists() or not (root(s+100)/'plans/open1.json').exists():time.sleep(2)
    data,sc=unit_data(s)
    def verify(a):
        for k in ('A','B','common'):
            if a[k] not in data['options']:raise ValueError('unknown ID')
    a=submit(root(s)/'calls/units',TASK,data,obj(A=text,B=text,common=text,prediction=text),verify)
    dst=root(s)/'plans/units.json'
    save_json(dst,dict(pool=pool(s),gpt={str(i):a[k]for i,k in zip(order(s),'AB')},shared=a['common'],
         stat={str(i):max(sc[i],key=sc[i].get) for i in order(s)},scores={str(i):sc[i]for i in sc},prediction=a['prediction']))
def schedule(s):
    items=load(root(parent(s))/'plans/units.json')['pool']
    for draw in [0,1]:
        for name,row in items.items():yield draw,name,row['bank']
        if draw==1:
            for arm in DIAG[:-1]:yield draw,arm,extend([],decision(s,arm,1,[]))
def path(s,draw,name):return W/'units'/str(s)/f'{draw}_{name}'
def controls(s,draw,t):
    return array(s,t+draw*16),parent(s)*1000+(t+draw*16)*20
if __name__=='__main__':
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=8)as pool0:list(pool0.map(select,PAIRS))
