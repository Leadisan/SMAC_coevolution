"""Frozen, stateless planner. Only the validated program is passed to the learner."""
from evidence4 import *
from paper_coev.coev_v5.llm_driver import request
import sys,time,concurrent.futures
MODEL='gpt-6.3-astra'
def obj(**kw):return dict(type='object',properties=kw,required=list(kw),additionalProperties=False)
def seq(v):return dict(type='array',items=v)
text=dict(type='string')
schema=obj(diagnosis=text,prediction=text,
    invent=seq(obj(name=text,purpose=text,gate=text,features=seq(text),reward=text,success=text)),
    revise=seq(obj(name=text,gate=text,reward=text)))
PROMPT="""Coach one real three-player Craftax-Coop team between practice rounds. No tools. Maximize native iron sword completion within 18 ticks on fresh layouts and when teammates' observable abilities change. Use successful, partial and failed trajectories to find high-value missing capabilities. Identify which new opportunities prior learning has opened, which interactions with existing skills have changed, and why. You decide what to learn, by whom, at which states, with what transition reward, and how to recombine or retire older skills. There is no menu, quota, or requirement to change what works. Give a concise evidence-based diagnosis and one falsifiable prediction. Keep expressions compact.
Mechanics: each tick all choose simultaneously. Separate rooms, shared observation, remote trading. Player 0 warrior has one stone and coal, a tree, a table and furnace. Player 1 forager has a tree. Player 2 miner has a stone, wooden pick, iron deposit and own table. All wood stocks initially zero except if reserve=1 warrior has one spare. Each tree yields ONE wood. Moving turns and advances one tile unless blocked by wall, resource or station. A move into a resource turns to face it. do harvests a cardinal adjacent faced tree (warrior or forager) or iron deposit (miner after pick upgrade). A request lasts ten ticks, one outstanding per requester, replaceable. A supplier may give to a current requester, one tick after asking at earliest. Simultaneous new request applies AFTER transfers. Warrior may request wood or iron; forager sends wood to warrior or miner, warrior can send wood to miner. Miner may request wood. Both can send at once (extra wood stuck on miner). Miner near own table with wood can upgrade to stone pick (consumes stone and wood). Miner can then mine iron, and send it to requesting warrior. Warrior with iron and wood near BOTH stations can forge (consumes all materials). Each action takes one tick. Near means within Chebyshev distance one. Redundant requests, already satisfied trades, unavailable interactions masked. No forced actions except waits after win, during forager delay and if no useful actions. Forager movement ends on harvest. Miner movement ends on mining. slowF=1 prevents forager actions for first 4 ticks, slowM=1 prevents miner MOVES at t=2,5,8,11,14,17 once upgraded. Flags may combine. No further resources.
Learning: A common warm start then 3 rounds of 3 batches each, each batch 1024 episodes, all players continuously train independent actors. Inputs include relative targets, adjacent walls, team flags, time. Base rewards include progress to forge, tree (forager), bench before upgrade and iron after upgrade, actual harvest, receipt, transfers, pick and shared sword success. Each invented skill adds trainable signed zero-initialized coefficients conditioned on learned state, separately for each role. A coefficient multiplies one action feature and adds to that role's logits when gate true. PPO learns strength and sign. Features must distinguish legal candidate actions in reachable states to have effect. Bonus reward paid to gated roles each step, summed then clipped to [-1,1] and multiplied by 0.6. Beware looping incentives. Older skills keep learning; revise changes the gate and reward of a named skill retaining weights, gate 0 disables. New names unique with nonempty features. success is a single transition diagnostic, separate from shaping. Use reward 0 if unneeded.
Use single Python-style numeric expressions only, + - * comparisons == != > < >= <=, and or not, parentheses, min(x,y) max(x,y) abs(x) sign(x) where(test,x,y). Booleans are 0 or 1. No dots, assignment, division, indexing, loops, other functions, prose or named intermediate values. Each feature is clipped to [-1,1] and MUST use a = candidate action. gate uses only current state, no a. reward and success can also use a (action taken) and post-step n_ variables. All expressions evaluated independently per role. t=0..17, role=0..2, prev=that role's preceding action or 0. Action constants 0..11: wait left right up down do askW askI giveW forge giveM upgrade. giveW means give to warrior, giveM to miner. Up decreases row and left decreases column.
Exact state fields in order: """+' '.join(NAMES)+""". Target minus player row,col. ty tx=warrior to table, uy ux=warrior to furnace, ly lx=warrior to tree, fy fx=forager to tree, my mx=miner to iron, by bx=miner to own bench. dt db=steps to respective forge or bench adjacency ignoring obstacles, dl df dm=Manhattan distances to harvest sites. faceT faceL faceF faceM=adjacent and facing that coordinate. near=near both forge stations; wood iron=warrior has each; fw mi=forager has wood, miner has iron; cut=warrior tree removed; win=forged; reqW reqI=active warrior requests; wdir fdir mdir=facing 1..4; wleft through mdown=adjacent wall flags. bench=at miner table; mw=miner has wood, pick=upgraded, reqM=active miner request, fc=forager tree gone. slowF slowM reserve=capabilities as above. fReady mMove=delay over and miner not on cooldown respectively, wQty mwQty=warrior and miner wood amounts. Harvest coordinates persist. Prefix any listed field with i_ for initial or n_ for next (reward and success only). No other names.
Evidence: latest_measured_round=0 means no intermediate outcomes available; plan prospectively. Greedy is 1024 dev plays. Exploring is a sampled probe at the warm start or the latest sampled PPO batch subsequently. Stages in order: miner received wood, upgraded, mined, iron delivered, sword made. last_stage_counts from none to all. Timelines list ticks as three actions (digits, A=giveM B=upgrade), colon, post-step digits near wood iron fw mi cut win reqW reqI bench mw pick reqM fc wQty mwQty. Initial is the ordered vector above. option_usage and training_signal per prior skill = active role-ticks, differentiated feature ticks, predicate hits, nonzero rewards, reward sum. change_l2 per feature. Follow the specific output contract below.\n"""
def submit(folder,body,data,format_,verify):
    assert not (W/'sealed.json').exists()
    prompt=PROMPT+body+'\n'+json.dumps(data,sort_keys=True,separators=(',',':'))
    p=folder/'accepted.json'
    if p.exists():
        item=load(p)
        assert item['payload_sha']==digest(data)
        verify(item['answer'])
        return item['answer']
    correction=''
    for _ in range(6):
        f=folder/('try_%02d'%len(list(folder.glob('try_*'))))
        try:
            a=request(prompt+correction,format_,f,'codex',MODEL,timeout=860)
            meta=load(f/'result.json')
            assert meta['model_requested']==MODEL and meta['effort']=='high' and meta['status']=='complete' and meta['model_reported'] in [None,MODEL]
            verify(a)
            save_json(p,dict(answer=a,attempt=f.name,payload_sha=digest(data),receipt=meta))
            print(folder.parent.parent.name,folder.name,'ok',round(meta['elapsed_seconds']),time.time(),flush=True)
            return a
        except Exception as exc:
            err=type(exc).__name__+' '+str(exc)[:180]
            print('retry',folder,err,flush=True)
            if (f/'response.json').exists():correction='\nPrevious response failed validation: '+err+'. Return the complete valid JSON. Use the exact variable list.'
            time.sleep(3)
    raise RuntimeError(str(f))
def order(s):
    return [s,s+100][::(1 if s%2 else -1)]
def initial_data(s):
    return {n:build(i,'open',1)for n,i in zip(['A','B'],order(s))}
def filtered(a):
    return dict(a,invent=[dict(x,gate='(role!=2) and ('+x['gate']+')')for x in a['invent']])
FIRST="""Paired prospective experiment. These two trajectories were obtained with IDENTICAL warrior, forager and layouts. Only the learned miner policy differs. Infer the difference from actions, timing and successes. Do not assume which is stronger. How does this change the most valuable thing for OTHER players to learn? For each team give your first-choice executable training package for round 1, naming the highest-value capability and observable evidence, changes to timing, recipient, coordination and potential harm as appropriate. Avoid arbitrary differentiation if one solution is best for both. Predict in advance the sign and approximate percentage-point impact of own versus transferring the other package on fresh native sword success. No menu or required number of features. For the causal assay only, we hold the miner at the observed weights for 3 batches, update warrior and forager, and test BOTH proposals in BOTH teams. Thus the compiler intersects all new gates this round with role!=2. In parallel all 3 learn in the continuing study with the same packages. Later rounds can freely address anyone. Return separate self-contained round 1 plans A and B only, revise empty. Use compact expressions and concise text."""
def propose(s):
    assert s in PAIRS
    for i in order(s):assert not (root(i)/'open1.json').exists()
    def verify(a):
        for n in ('A','B'):
            assert a[n]['revise']==[]
            validate(extend([],filtered(a[n])))
    result=submit(root(s)/'calls'/'initial',FIRST,initial_data(s),obj(A=schema,B=schema),verify)
    for n,i in zip(['A','B'],order(s)):
        a=filtered(result[n])
        save_json(root(i)/'plans/open1.json',a)
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(propose,PAIRS))
