"""Compact immutable planner evidence. No resampling for rejected syntax or empty interventions."""
from contract import *
import concurrent.futures,time
from paper_coev.coev_v5.llm_driver import request
from paper_coev.protocol import digest
from smac.summary9 import details
import traces9 as tr
MODEL='gpt-6.3-astra'
COMMON="""Frozen three-round coach. No tools. Aim for whole-team success. Infer what becomes useful as capabilities change, e.g. a newly frequent opportunity, interference, timing or roles. Include wins and failures. No prescribed curriculum. Return two separable interventions for this next round only. Use concise expressions. Diagnosis and prediction <=45 words each; forecast an observable tradeoff. No need to fill slots.
D invent: 0-3 uniquely named new skills. Include purpose briefly, intrinsic gate, 1-4 candidate action features distinguishing legal actions, per-step reward ('0' allowed), success (diagnostic numeric predicate only). Old skills keep training. Each feature clipped [-1,1]; each coefficient starts zero, PPO learns its sign & strength 1.5*tanh(context @ weights) with local context and neural hidden features. A positive reward does not hardcode an action. Avoid loops. Sum of intrinsic bonuses clipped [-1,1] before scaling.
T is a complete replacement of standing tactics. If library empty leave all T arrays empty. Only reference names ALREADY in library. revise_gate overrides an OLD execution gate during training & deployment, not its reward gate; '0' suppresses. route scales learned contributions [0,2] (default 1, optional candidate-action dependence). priority adds bounded soft logit preferences for team coordination, each has state-only when and candidate-action score, total clipped [-0.85,0.85]. Never alter legal masks.
Use only numeric expressions with Python + - * comparisons < <= == != >= > and or not ( ) min max abs sign where(condition,x,y); no indexing, assignment, helpers, division or dotted names. Booleans numeric. Latest measured round 0 means only initial evidence. Forecast unseen practice. Profiles: each skill's signed average logit contribution, flips = greedy choices changed when subtracting its output at the SAME visited state. Probe compares keeping vs disabling the most decision-changing skill for whole dev episodes. saved=only full wins, lost=only disabled wins. Small samples noisy. Do not infer causal value from weights alone.
"""
SM="""CAUTION shoot is legal enemy count, NOT cooldown. No weapon cooldown sensor. A visible enemy within normalized distance <=0.60 for Stalker or <=0.222 for Zealot implies shoot>0. Don't require shoot==0 in weapon range. Infer previous attempts via prev, not an oracle. No hidden observations. Features must use a candidate variable; reward and success can also use candidate variables, evaluated for action taken (no next-state variables). Bonus scale .08. Profiles [steps,flips,chosen,west,east,atk]. Each group has games, wins, link (lead <=6 from ally before loss), joint (then same target), joint_wins, lead lost by tick12. Example [win,lead_slot,rows]; row [t,alive,shooters,attacks,maxSame,5 actions,leadGap,sameTargetLead,leadHP,leadShield,x,y,enemyDeathsAfter] (hp,shield,x,y x100)."""
CR="""Profiles by role [steps,flips,chosen,wait,do,giveM]. Stages = miner received wood, upgrade, mine, iron delivered, sword. Histogram starts at none. Counts are [episodes,wins]. Greedy dev 1024. Example initial is ordered vector, each tick three action digits (A=10 B=11), colon, post-step flags near wood iron fw mi cut win reqW reqI bench mw pick reqM fc wQty mwQty. Probe strata defined by initial distance to iron (<=4 vs longer)."""
def smpacket(x,full,s):
    out={};rng=np.random.default_rng(s)
    for role in ['stalker','zealot']:
        for far in [False,True]:
            g=[v for v in x['dev'] if v['far']==far and v['vanguard']==role and 'win'in v]
            h=[details(e)for e in g]
            row=[len(g),sum(v['win']for v in g),sum(v['link']>=0 for v in h),sum(v['joint']>=0 for v in h),sum(v['joint']>=0 and v['win'] for v in h),sum(not v['trace'][min(12,len(v['trace'])-1)][14]for v in g)]
            obj={'counts':row}
            if full:
                samples=[]
                for w in [0,1]:
                    pool=[i for i,v in enumerate(g)if v['win']==w]
                    if not pool:continue
                    i=int(rng.choice(pool));e=g[i];t=e['trace']
                    ix=sorted({0,4,10,h[i]['link'],h[i]['first_loss'],h[i]['enemy_down'],len(t)-1})
                    samples.append([w,e['slot'],[[j]+[t[j][m]for m in [0,2,3,4,7,8,9,10,11,12,13,15,16,17,18,19]]for j in ix if 0<=j<len(t)]])
                obj['examples']=samples
            out[role+('_far'if far else '_near')]=obj
    return out
def packet(domain,d,k,full,s):
    x=read(d/(k+'.json'))
    if domain=='smac':out=smpacket(x,full,s)
    else:
        with np.load(d/(k+'_dev.npz'))as z:
            hist=tr.measure(z)
            out=dict(last_stage_counts=hist['last_stage_counts'],counts=hist['episode_and_win_counts'])
            if full:out['examples']=tr.examples(z,1,s)
    if full and k!='base':
        out['probe']=x['probe']
        out['profiles']={name:{st:list(p[key]for key in (['steps','flips','chosen','west','east','atk'] if domain=='smac'else ['steps','flips','chosen','wait','do','giveM']))for st,p in by.items()} for name,by in x['skill_profiles'].items()}
        out['train_usage_active_differentiated']=[list(map(int,u[:2]))for u in x['usage']]
        out['success_hits_dev']=x['hits']
    return out
def build(domain,s,a,r):
    d=W/domain/str(s);top=0 if a=='open'else r-1
    x=read(d/(key(a,r-1)+'.json'))
    return dict(round_to_design=r,latest_measured_round=top,library=x['bank'],standing_tactics=x.get('tactics',blank()),
        feedback=[packet(domain,d,key(a,t),t==top,s)for t in range(top+1)])
def prompt(domain,data):
    task=(V/domain/'task.txt').read_text().replace('@NAMES@',' '.join(tr.NAMES))
    return COMMON+task+'\n'+(SM if domain=='smac'else CR)+'\n'+json.dumps(data,sort_keys=True,separators=(',',':'))
def ask(domain,s,a,r):
    d=W/domain/str(s);k=node(a,r);base=d/'calls'/k
    assert not (W/domain/'sealed.json').exists()
    data=build(domain,s,a,r);body=prompt(domain,data)
    assert len(body)<55000
    for it in range(3):
        folder=base/f'try_{it}'
        if (folder/'result.json').exists() and read(folder/'result.json')['status']=='complete':
            ans=read(folder/'response.json')
        elif folder.exists():continue
        else:
            try:ans=request(body,schema,folder,'codex',MODEL,timeout=960)
            except Exception as exc:
                print('transport',domain,s,k,it,type(exc).__name__,str(exc)[:150],flush=True)
                if it<2:time.sleep(45*(it+1))
                continue
        m=read(folder/'result.json')
        assert m['model_requested']==MODEL and m['model_reported']in (MODEL,None)and m['effort']=='high'and m['returncode']==0
        assert (folder/'prompt.txt').read_text()==body
        plan,drops=accept(domain,data,ans)
        save(base/'accepted.json',dict(attempt=folder.name,receipt=m,dropped=drops,payload=digest(data)))
        save(d/'plans'/(k+'.json'),plan)
        print('ok',domain,s,k,len(plan['invent']),len(plan['revise_gate']),drops,m['usage']['input_tokens'],m['usage']['output_tokens'],time.time(),flush=True)
        return
    raise RuntimeError(str(base))
def run():
    todo=[(dom,s,a,r)for a,r in CALLS for dom in ['smac','craft']for s in SEEDS9[dom]]
    jobs={};start=time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=16)as pool:
        while todo or jobs:
            assert time.time()-start<30000
            for task,f in list(jobs.items()):
                if f.done():f.result();del jobs[task]
            for dom,s,a,r in todo.copy():
                d=W/dom/str(s);t=(dom,s,a,r)
                if (d/'plans'/(node(a,r)+'.json')).exists():todo.remove(t);continue
                if not (d/(key(a,r-1)+'.json')).exists():continue
                if len(jobs)>=(2 if (time.time()-start<12)else 16):break
                jobs[t]=pool.submit(ask,*t);todo.remove(t)
            for dom in SEEDS9:
                if not any(t[0]==dom for t in todo+list(jobs)) and not (W/dom/'logs/plan.exit').exists():
                    (W/dom/'logs/plan.exit').write_text('0\n')
            time.sleep(2)
    print('complete',time.time())
if __name__=='__main__':run()
