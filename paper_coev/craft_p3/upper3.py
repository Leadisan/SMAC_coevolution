"""Frozen, stateless planner. Only the validated program is passed to the learner."""
from evidence3 import *
from paper_coev.coev_v5.llm_driver import request
import sys,time,concurrent.futures
MODEL='gpt-6.3-astra'
def obj(**kw):return dict(type='object',properties=kw,required=list(kw),additionalProperties=False)
def seq(v):return dict(type='array',items=v)
text=dict(type='string')
schema=obj(diagnosis=text,prediction=text,
    invent=seq(obj(name=text,purpose=text,gate=text,features=seq(text),reward=text,success=text)),
    revise=seq(obj(name=text,gate=text,reward=text)))
PROMPT="""Coach one real Craftax-Coop team between practice rounds. No tools. Optimize the fraction actually crafting a stone sword by the end of tick 10 on fresh layouts. Inspect the provided trajectories, including successes and failures. Infer a missing capability or productive new interaction from your own evidence. Invent executable, reusable conditional policies. You decide what to learn, which agents act, how, when, what transitions to reinforce, how existing skills are combined or retired. There is no menu, quota or need to change what works. Distinguish something good for immediate execution from what improves the next learned policy. Keep your diagnosis grounded in observed events and give one testable prediction. Be concise.
Mechanics: three agents in separate rooms (numbered 0 warrior, 1 forager with one tree, 2 miner with one stone and a wooden pick). Warrior has a table and a separate tree. Arms start empty. Signed relative row and column = target minus player. Moving turns and advances one grid square unless blocked; trees, rock and table block but moving into them turns to face them. A cardinally adjacent facing player can harvest with do; harvesting consumes a tick. Warrior can request a missing resource (one request outstanding, persists until replaced). Once requested the appropriate supplier may give remotely if stocked, starting NEXT tick. A transfer on the same tick as changing request serves the PREVIOUS request. Warrior can craft only if already holding both materials and within Chebyshev distance one of table; consumes one tick. Simultaneous actions, one per agent, no forced calls. Invalid or redundant interactions masked. After winning all actions wait. Walls may block. Suppliers can only wait or give once carrying. All agents observe team information.
Learning: 4 batches of all-agent PPO before round 1, then 4 rounds each adding 3 batches of 1024 ten-tick episodes. Keep all actors learning. Inputs include relative geometry and current team readiness. Base reward includes potential progress to table or supplier target, harvest/delivery, warrior material receipt and shared terminal win. Every invented skill adds independent, zero-initialized, trainable signed coefficients conditioned on a learned state representation for each role. Each coefficient multiplies one of your action features and adds to that role's action logits when gate is true. PPO learns sign and strength from interaction. A skill can contain as many action features as useful. For useful gradients its features must distinguish legal actions on states actually encountered. Bonus reward is paid to gated roles each step, summed and clipped to [-1,1] then multiplied by 0.6. A score is not an action command. Repeated rewards may encourage loops. Old skills keep learning. revise changes the gate and reward of a named existing skill while retaining weights; gate 0 disables. New skill names unique. No free code. A new skill needs nonempty features. success is a diagnostic predicate over a single transition, independent of shaping. Use 0 reward when unnecessary.
Expressions are single, small Python-style arithmetic expressions over numbers, using + - * comparisons == != > < >= <=, and or not, parentheses, min(x,y) max(x,y) abs(x) sign(x) where(test,x,y). Booleans are 0 or 1. No dots, indexing, assignment, division, loops, other functions or prose in expressions. Features are clipped to [-1,1] and MUST each use variable a, the candidate action. gate uses only current state, no a. Reward and success use current state plus actual a and optional post-step n_ variables. All expressions evaluated independently for each role. t=0..9, role=0..2, prev=that role's last action or 0. Action constants in order 0..9: wait left right up down do askW askS give craft. up decreases row, left decreases column.
Exact state variables in initial order: """+' '.join(NAMES)+""". ty tx=warrior to table, ly lx=warrior to local tree, fy fx=forager to own tree, my mx=miner to stone. dt=remaining cardinal steps to table adjacency ignoring obstacles, dl df dm=Manhattan distances to respective harvest sites. faceT faceL faceF faceM=adjacent and facing that object coordinate. near=at table; wood stone=warrior holds each; fw ms=supplier carrying; cut=warrior tree removed; win=crafted; reqW reqS=active requests; wdir fdir mdir=facing direction 1..4; wleft through mdown=adjacent wall flags. Coordinates still refer to original sites after harvesting. Prefix any listed state field with i_ for initial and (reward or success only) n_ for next. All other variable names invalid.
Evidence: latest_measured_round=0 means no intermediate outcomes available, plan prospectively. Greedy is 1024 deterministic dev plays. Exploring is most recent sampled PPO batch. Each timeline string contains successive ticks as three action DIGITS in role order, colon, post-step flag digits in order near wood stone fw ms cut win reqW reqS. Initial is the ordered vector above. option_usage and training_signal per prior skill = active role-ticks, ticks with differentiated action features, predicate hits, nonzero rewards, reward sum. change_l2 by feature. Output one round only.\n"""
def ask(s,arm,r):
    d=root(s)
    k=key(arm,r)
    p=d/'plans'/(k+'.json')
    out=d/'calls'/k
    if p.exists():
        assert load(p)==load(out/'accepted.json')['answer']
        return
    assert not (W/'sealed.json').exists()
    if arm=='open':assert not (d/'open1.json').exists()
    data=build(s,arm,r)
    prompt=PROMPT+json.dumps(data,sort_keys=True,separators=(',',':'))
    correction=''
    for _ in range(5):
        f=out/('try_%02d'%len(list(out.glob('try_*'))))
        try:
            a=request(prompt+correction,schema,f,'codex',MODEL,timeout=440)
            meta=load(f/'result.json')
            assert meta['model_requested']==MODEL and meta['effort']=='high' and meta['status']=='complete' and meta['model_reported'] in [None,MODEL]
            lib=extend(data['library'],a)
            validate(lib)
            save_json(out/'accepted.json',dict(answer=a,attempt=f.name,payload_sha=digest(data),receipt=meta))
            save_json(p,a)
            print(s,k,'features',dim(lib),'new',[x['name']for x in a['invent']],'revised',[x['name']for x in a['revise']],flush=True)
            return
        except Exception as exc:
            err=type(exc).__name__+' '+str(exc)[:180]
            print('retry',s,k,err,flush=True)
            if (f/'response.json').exists():correction='\nPrevious output did not pass syntax validation: '+err+'. Return a complete valid proposal. Follow the exact variable list.'
            time.sleep(3)
    raise RuntimeError(str(f))
def run_job(arg):
    s,stage=arg
    if stage=='open':
        for i in range(1,5):ask(s,'open',i)
    else:ask(s,stage[:-1],int(stage[-1]))
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(run_job,[(s,stage) for stage in sys.argv[1:] for s in SEEDS]))
