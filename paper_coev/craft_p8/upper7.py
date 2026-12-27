"""Frozen, stateless planner. Only the validated program is passed to the learner."""
from evidence4 import *
from paper_coev.coev_v5.llm_driver import request
import sys,time,concurrent.futures
PROVIDER='agy'
MODEL='gemini-4-neon-high'
def obj(**kw):return dict(type='object',properties=kw,required=list(kw),additionalProperties=False)
def seq(v):return dict(type='array',items=v)
text=dict(type='string')
schema=obj(diagnosis=text,prediction=text,
    invent=seq(obj(name=text,purpose=text,gate=text,features=seq(text),reward=text,success=text)),
    route=seq(obj(name=text,scale=text)),priority=seq(obj(when=text,score=text)))
PROMPT="""Coach one real three-player Craftax-Coop team between practice rounds. No tools. Maximize native iron sword completion within 18 ticks on fresh layouts and when teammates' observable abilities change. Use successful, partial and failed trajectories to find high-value missing capabilities. Identify which new opportunities prior learning has opened, which interactions with existing skills have changed, and why. You decide what to learn, by whom, at which states, with what transition reward, and how to recombine or retire older skills. There is no menu, quota, or requirement to change what works. Give a concise evidence-based diagnosis and one falsifiable prediction. Keep expressions compact.
Mechanics: each tick all choose simultaneously. Separate rooms, shared observation, remote trading. Player 0 warrior has one stone and coal, a tree, a table and furnace. Player 1 forager has a tree. Player 2 miner has a stone, wooden pick, iron deposit and own table. All wood stocks initially zero except if reserve=1 warrior has one spare. Each tree yields ONE wood. Moving turns and advances one tile unless blocked by wall, resource or station. A move into a resource turns to face it. do harvests a cardinal adjacent faced tree (warrior or forager) or iron deposit (miner after pick upgrade). A request lasts ten ticks, one outstanding per requester, replaceable. A supplier may give to a current requester, one tick after asking at earliest. Simultaneous new request applies AFTER transfers. Warrior may request wood or iron; forager sends wood to warrior or miner, warrior can send wood to miner. Miner may request wood. Both can send at once (extra wood stuck on miner). Miner near own table with wood can upgrade to stone pick (consumes stone and wood). Miner can then mine iron, and send it to requesting warrior. Warrior with iron and wood near BOTH stations can forge (consumes all materials). Each action takes one tick. Near means within Chebyshev distance one. Redundant requests, already satisfied trades, unavailable interactions masked. No forced actions except waits after win, during forager delay and if no useful actions. Forager movement ends on harvest. Miner movement ends on mining. slowF=1 prevents forager actions for first 4 ticks, slowM=1 prevents miner MOVES at t=2,5,8,11,14,17 once upgraded. Flags may combine. No further resources.
Learning: A common warm start then 3 rounds of 3 batches each, each batch 1024 episodes, all players continuously train independent actors. Inputs include relative targets, adjacent walls, team flags, time. Base rewards include progress to forge, tree (forager), bench before upgrade and iron after upgrade, actual harvest, receipt, transfers, pick and shared sword success. Each invented skill adds trainable signed zero-initialized coefficients conditioned on learned state, separately for each role. A coefficient multiplies one action feature and adds to that role's logits when gate true. PPO learns strength and sign. Features must distinguish legal candidate actions in reachable states to have effect. Bonus reward paid to gated roles each step, summed then clipped to [-1,1] and multiplied by 0.6. Beware looping incentives. Older skills keep learning, their definitions and rewards stay fixed. New names unique with nonempty features. success is a single transition diagnostic, separate from shaping. Use reward 0 if unneeded.
Use single Python-style numeric expressions only, + - * comparisons == != > < >= <=, and or not, parentheses, min(x,y) max(x,y) abs(x) sign(x) where(test,x,y). Booleans are 0 or 1. No dots, assignment, division, indexing, loops, other functions, prose or named intermediate values. Each feature is clipped to [-1,1] and MUST use a = candidate action. gate uses only current state, no a. reward and success can also use a (action taken) and post-step n_ variables. All expressions evaluated independently per role. t=0..17, role=0..2, prev=that role's preceding action or 0. Action constants 0..11: wait left right up down do askW askI giveW forge giveM upgrade. giveW means give to warrior, giveM to miner. Up decreases row and left decreases column.
Exact state fields in order: """+' '.join(NAMES)+""". Target minus player row,col. ty tx=warrior to table, uy ux=warrior to furnace, ly lx=warrior to tree, fy fx=forager to tree, my mx=miner to iron, by bx=miner to own bench. dt db=steps to respective forge or bench adjacency ignoring obstacles, dl df dm=Manhattan distances to harvest sites. faceT faceL faceF faceM=adjacent and facing that coordinate. near=near both forge stations; wood iron=warrior has each; fw mi=forager has wood, miner has iron; cut=warrior tree removed; win=forged; reqW reqI=active warrior requests; wdir fdir mdir=facing 1..4; wleft through mdown=adjacent wall flags. bench=at miner table; mw=miner has wood, pick=upgraded, reqM=active miner request, fc=forager tree gone. slowF slowM reserve=capabilities as above. fReady mMove=delay over and miner not on cooldown respectively, wQty mwQty=warrior and miner wood amounts. Harvest coordinates persist. Prefix any listed field with i_ for initial or n_ for next (reward and success only). No other names.
Evidence: latest_measured_round=0 means no intermediate outcomes available; plan prospectively. Greedy is 1024 dev plays. Exploring is a sampled probe at the warm start or the latest sampled PPO batch subsequently. Stages in order: miner received wood, upgraded, mined, iron delivered, sword made. last_stage_counts from none to all. Timelines list ticks as three actions (digits, A=giveM B=upgrade), colon, post-step digits near wood iron fw mi cut win reqW reqI bench mw pick reqM fc wQty mwQty. Initial is the ordered vector above. option_usage and training_signal per measured skill in usage_names order = active role-ticks, differentiated feature ticks, predicate hits, nonzero rewards, reward sum. change_l2 per learned feature column. Follow the specific output contract below.\n"""
BODY="""You are proposing two separable interventions. Do not assume both will be executed. No tools or other output.
D (invent) specifies what PPO should learn next: arbitrary new skills. Intrinsic gate defines where each new skill can be practiced and used. Only the learned coefficients can turn these features into behavior. Do not duplicate existing programs. Include a transition reward or 0, and a measurable success expression. No editing of existing rewards.
T (route and priority) specifies how to coordinate skills ALREADY in library. This does not add trainable parameters or rewards. Each round return a COMPLETE replacement for standing_tactics, including entries you retain. route can rescale individual old skills' learned logit contributions per role, time, state or candidate action. 'name' must match one existing name, 'scale' is an expression clipped [0,2], default 1, 0 silences. priority entries: 'when' is a state/role gate without a, 'score' is a numeric expression using candidate a. Add the resulting soft action priorities to logits, sum clipped [-1.25,1.25]. Use for team arbitration, role, timing, targeting, and handover without prescribing a full controller. All T expressions use only current variables (including i_ and prev); no n_. All programs remain subject to legal masks. T is active in practice and deployment. If library is empty return route and priority empty. Once programs exist, distinguish observed behavior from predictions, preserve working interactions and address observed coordination costs. No rewards or features inside T. Give a concise prediction about whole-task improvement and a plausible cause of regression. This is a three-round total budget. Stale observations mean forecast intervening practice. Do not invent measurements.\n"""
def accept(data,answer):
    bank=data['library']
    out=dict(answer,invent=[],route=[],priority=[]); drops=[]
    for g in ('invent','route','priority'):
        for h in answer[g]:
            try:
                if g=='invent':
                    validate(extend(bank,dict(invent=out[g]+[h],revise=[])))
                else:
                    if not bank:raise ValueError('empty library')
                    check_tactics(bank,dict(out,**{g:out[g]+[h]}))
            except Exception as e:drops.append([g,h.get('name',''),type(e).__name__]);continue
            out[g].append(h)
    return out,drops
def prompt(data):
    return PROMPT+BODY+'\n'+json.dumps(data,sort_keys=True,separators=(',',':'))
def ask(s,arm,r):
    assert not (W/'sealed.json').exists()
    k=node(arm,r)
    folder=root(s)/'calls'/k
    p=root(s)/'plans'/(k+'.json')
    if p.exists():return
    data=build(s,arm,r)
    body=prompt(data)
    for attempt in range(8):
        fs=sorted(folder.glob('try_*'))
        if fs and (fs[-1]/'result.json').exists() and load(fs[-1]/'result.json')['status']=='complete':
            f=fs[-1];a=load(f/'response.json')
        else:
            f=folder/f'try_{len(fs):02}'
            try:a=request(body,schema,f,PROVIDER,MODEL,timeout=990)
            except Exception as err:
                print('transport',s,k,type(err).__name__,flush=True)
                time.sleep(6+attempt*15);continue
        meta=load(f/'result.json')
        assert meta['provider']==PROVIDER and meta['model_requested']==MODEL and meta['status']=='complete' and meta['model_reported']==MODEL and meta['returncode']==0
        assert (f/'prompt.txt').read_text()==body
        answer,dropped=accept(data,a)
        save_json(folder/'accepted.json',dict(attempt=f.name,payload=digest(data),edits=dropped,answer=answer,receipt=meta))
        save_json(p,answer)
        print(s,k,'ok',round(meta['elapsed_seconds']),len(answer['invent']),len(answer['route']),len(answer['priority']),dropped,time.time(),flush=True)
        return
    raise RuntimeError(str(folder))
