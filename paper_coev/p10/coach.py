from features import *
from paper_coev.protocol import digest
from paper_coev.coev_v5.llm_driver import request
import concurrent.futures,threading,collections
MODEL='gpt-6.3-astra'
def obj(**props):return dict(type='object',properties=props,required=list(props),additionalProperties=False)
st=dict(type='string')
schema=obj(predecessor=st,diagnosis=st,handoff=st,prediction=st,
           skill=obj(name=st,purpose=st,gate=st,features=dict(type='array',items=st,minItems=4,maxItems=4),reward=st,success=st))
GUIDE="""You are the frozen team coach. Use these traces and actual policies to identify ONE high-value next ability in a sequence of cooperative skills. Output only the requested JSON. No tools. No tactics edits. Do not just imitate a scripted action or repeat what the existing tactic already accomplishes.
Pick predecessor by EXACT existing skill name. Explain what that old skill enables earlier, what a unit could observe LATER that would make the NEW ability useful, which teammate or unit benefits and the remaining shortfall. Infer the role, timing, beneficiary/target and capability yourself. The old skill may create an opportunity even if a battle is ultimately lost. Look for reach and conversion changes between the historical and latest panels, and opportunities reduced in the contemporaneous disabled-library comparison. Prefer opportunities with sufficient learning coverage. Use supporting counts and a contrary case. Do not assert individual causation from a whole-bank switch. State uncertainty if the link is weak. Forecast a testable benefit and cost when the named predecessor is present vs disabled. Diagnosis, handoff, prediction <=42 words each. Purpose <=22 words.
The existing policy, tactics and all old skills keep training with unchanged definitions. The new gate is your proposed observable follow-up opportunity. It must NOT be defined by predecessor activation, clock alone or a desired future outcome. Use local evidence of the resulting situation. Only a legal action difference can create an opportunity. The new skill is a contextual residual. Supply EXACTLY four compact candidate-action features, diverse conditional controls for choices that PPO could learn in those states. Each feature uses a candidate variable. Scores are additive, features clipped [-1,1]; learned coefficients start exactly zero, signed 1.5*tanh of linear local and hidden features. No hard action override. Reward on gated actions can be 0 or a concise shaping signal, combined with old bonuses clipped to [-1,1] scaled .08 on top of native team reward. Avoid per-tick exploits. Success is a separate numeric action predicate, diagnostic only. Name must be new.
Use single Python numeric expressions with + - * comparisons < <= == != >= > and or not, parentheses, min max abs sign where(condition,x,y). No /, indexing, dotted names or undefined variables. Gate uses state only. Reward and success may include action variables for the selected action. No next state or privileged inputs.
"""
FORMAT="""History contains 24 separate openings. Latest and its disabled counterpart each use 32 identical paired openings (disabled zeros all skill scores, retains neural policy and fixed priorities). Trials vary; no guarantee of improvement. Per stratum counts = [games,wins,link,joint,first_kill_intact,intact_and_won,lead_dead_by_tick12,at_least_three_attackers_before_first_loss,all_five_attack_before_loss]. Link = ally within 6 of lead before ally loss. Joint = lead shares attack after link. First_kill_intact = all five alive at start of first enemy kill tick. Changes = [saved,lost,full_only_intact,off_only_intact]. Profiles per skill=[active unit-ticks,greedy flips on removing this skill on the SAME state,mean chosen logit contribution]. Samples include both wins and losses where possible. Each is [win,lead_slot,disabled_win,rows]. Row=[tick,alive,shooters,attacks,largest_same_target,5 actions,leadGap,leadSharesAttack,leadHP%,shield%,x%,y%,cumulativeEnemyDeathsAfter]. Negative gap means unavailable. Aggregated team diagnostics guide training only.
"""
def event(v):
    t=np.asarray(v['trace'])
    def first(c):
        ix=np.flatnonzero(c);return int(ix[0]) if len(ix) else -1
    alive=t[:,0]==5
    link=first(alive&(t[:,12]>=0)&(t[:,12]<=6))
    same=first(alive&(t[:,13]>0)&(np.arange(len(t))>=link)) if link>=0 else -1
    kill=first(t[:,19]>0);loss=first(~alive)
    intact=kill>=0 and alive[kill]
    return [int(i)for i in (1,v['win'],link>=0,same>=0,intact,intact and v['win'],not t[min(12,len(t)-1),14],
                    (alive&(t[:,3]>=3)).any(),(alive&(t[:,3]>=5)).any())],[link,kill,loss]
def pack(s,p):
    d=path(s);row=read(d/(p+'.json'))
    def raw(k):return read(d/(k+'.dev.json'))
    a,x,y=raw('anchor'),raw(p+'full'),raw(p+'off')
    result={}
    for i,name in enumerate(['stalker_near','zealot_near','stalker_far','zealot_far']):
        early,full,off=[v['episodes'][i::4] for v in (a,x,y)]
        stats=[np.array([event(g)[0]for g in h])for h in (early,full,off)]
        delta=stats[1]-stats[2]
        change=[int((delta[:,j]==sg).sum())for j in (1,4) for sg in (1,-1)]
        traces=[]
        for win in (0,1):
            options=[j for j,v in enumerate(full)if v['win']==win]
            if not options:continue
            j=min(options,key=lambda m:(off[m]['win']==win,(m+s)%8))
            v=full[j];t=v['trace']
            ix=sorted({0,5,10,*event(v)[1],len(t)-1})
            rows=[[j0]+[t[j0][m]for m in [0,2,3,4,7,8,9,10,11,12,13,15,16,17,18,19]]for j0 in ix if 0<=j0<len(t)]
            traces.append([win,v['slot'],off[j]['win'],rows])
        profiles={k:[b[name][z]for z in ('steps','flips','chosen')] for k,b in x['profiles'].items()}
        result[name]=dict(zip(['history','latest','disabled'],[m.sum(0).tolist() for m in stats]),changes=change,examples=traces,profiles=profiles)
    return dict(library=row['bank'],standing_tactics=row['tactics'],evidence=result)
def prompt(s,p):
    return GUIDE+(S/'task.txt').read_text()+FORMAT+json.dumps(pack(s,p),sort_keys=True,separators=(',',':'))
def accept(s,p,ans):
    d=path(s);x=read(d/(p+'.json'));bank=x['bank'];h=ans['skill']
    names=[q['name']for q in bank]
    try:
        assert ans['predecessor']in names,'unknown predecessor'
        assert h['name'] and h['name']==h['name'].strip() and h['name']not in names and len(h['features'])==4,'name or features'
        assert not any(isinstance(z,ast.Name)and z.id in ACTION_VARS for z in ast.walk(parse(h['gate']))),'gate is action dependent'
        validate(extend(bank,dict(invent=[h])),x['tactics'])
        with np.load(d/(p+'full.local.npz'))as z:
            state,act=compute(z['o'],z['av'],z['prev'],z['t']);state['lead']=z['lead'][:,:,None].astype('f')
            np.broadcast_to(expr(h['success'],{**state,**act}),z['av'].shape)
            _,_,ev,_=signals([h],z['o'],z['av'],z['prev'],z['t'],z['lead'],blank())
            hits=int(ev[0][...,1].sum())
        return dict(invent=[h],predecessor=ans['predecessor'],dropped=None,exposure=hits)
    except (AssertionError,KeyError,ValueError,TypeError,ArithmeticError,SyntaxError) as e:
        return dict(invent=[],predecessor=ans['predecessor']if ans['predecessor']in names else None,dropped=[type(e).__name__,str(e)[:80]],exposure=0)
lock=threading.Lock()
def plan(s,p):
    d=path(s);to=d/(p+'.plan.json')
    assert not (Z/'sealed.json').exists()
    if to.exists():return
    body=prompt(s,p)
    assert len(body)<45000
    for j in range(2):
        folder=d/'calls'/p/str(j)
        if folder.exists():
            if not (folder/'result.json').exists()or read(folder/'result.json')['status']!='complete':continue
            ans=read(folder/'response.json')
        else:
            with lock:
                if j:
                    flags=list(Z.glob('3*/calls/*/permit'))
                    assert len(flags)<4,'global retry cap'
                    (folder.parent/'permit').touch(exist_ok=False)
            try:ans=request(body,schema,folder,'codex',MODEL,timeout=800)
            except Exception as e:
                print('failed',s,p,j,type(e).__name__,str(e)[:100],flush=True)
                if j or (folder/'response.json').exists():raise
                time.sleep(30);continue
        m=read(folder/'result.json')
        assert m['status']=='complete' and m['model_requested']==MODEL and m['model_reported']in [MODEL,None] and m['effort']=='high'
        assert (folder/'prompt.txt').read_text()==body and digest(ans)==m['response_sha256']
        y=accept(s,p,ans)
        save(to,dict(**y,attempt=j,receipt=sha(folder/'result.json'),raw=digest(ans)))
        print('ok',s,p,ans['predecessor'],ans['skill']['name'],y['dropped'],y['exposure'],m['usage']['input_tokens'],m['usage']['output_tokens'],time.time(),flush=True)
        return
    raise RuntimeError(str(folder))
def run():
    todo=[(s,p)for s in SEEDS for p in (['A','B']if s%2 else ['B','A'])]
    jobs={};start=time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=12)as pool:
        while todo or jobs:
            assert time.time()-start<14400
            for task,f in list(jobs.items()):
                if f.done():f.result();del jobs[task]
            for s,p in todo.copy():
                if (path(s)/(p+'.plan.json')).exists():todo.remove((s,p));continue
                if not (path(s)/'diag.json').exists():continue
                if len(jobs)>=(2 if not list(Z.glob('3*/*.plan.json')) else 12):break
                if len(list(Z.glob('3*/calls/*/0/request.json')))>=2 and not list(Z.glob('3*/*.plan.json')):break
                jobs[s,p]=pool.submit(plan,s,p);todo.remove((s,p))
            time.sleep(2)
    print('complete',time.time())
if __name__=='__main__':run()
