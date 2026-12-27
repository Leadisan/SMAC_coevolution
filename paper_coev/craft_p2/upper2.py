from controls import *
from paper_coev.coev_v5.llm_driver import request
import concurrent.futures,sys,time,os
MODEL='gpt-6.3-astra'
def obj(**kw):return dict(type='object',properties=kw,required=list(kw),additionalProperties=False)
def choices(items):return dict(type='string',enum=items)
def integer(lo,hi):return dict(type='integer',minimum=lo,maximum=hi)
def seq(x,m,n):return dict(type='array',items=x,minItems=m,maxItems=n)
schema=obj(routes=seq(choices(PLANLIST),8,8),blend=integer(0,75),
           demands=seq(obj(skill=choices(SK),where=choices(CONTEXTS),goal=choices(GOALS),due=integer(2,10),
                           extra=integer(0,100),weight=integer(100,220)),0,3),
           hypothesis=dict(type='string'),prediction=dict(type='string'))
CONTEXT="""You are the between-round coach for one real Craftax-Coop team. No tools. Plan ONE two-batch practice round. Only metric is probability of crafting a stone sword by tick 10 on new layouts. All roles keep learning via PPO. One training batch is 1024 joint episodes with randomized plots; all roles and optimizer states persist. After the 2-batch base there are four rounds, each adds two batches. Shaping augments base rewards; preserve generality. No credit for changing a good plan.
Independent learned skills: table=warrior navigate adjacent to crafting table (diagonal allowed); timber=forager reach tree, face it and DO; ore=miner with wood pickaxe reaches stone, faces and DO; local=warrior personally chops its own alternative tree then table skill takes over. Separate plots, each participant sees its initial target. Forager and miner always try to produce until warrior owns that material. Warrior can request wood or stone only one at a time; request costs one action, responders GIVE remotely as soon as ready from NEXT tick. Craft needs both resources and adjacency, costs a tick. Warrior travels during waits. Self-chop can save a whole wait but delay the table or sacrifice an early second request. Remote and local collection can overlap. No direct way to give earlier than harvesting.
You control the entire 8-cell practice program. Each route has one letter + cutoff k=2..10. s=remote, request stone first; w=remote, wood first. l=ask stone first and try self-chop (no wood request while trying); r=ask wood first and race self-chop. For the first k ticks follow this preference. After k ticks stop self-chopping and reverse request priority if both missing. Always request the remaining resource when one has arrived (except l while still trying self-chop). A request uses the warrior's action. s10,w10,l10 never switch before timeout. Choose how to reuse the old remote routines and combine with local, where and when, including new cutoffs if justified. blend is percent of practice using your tactics. The rest uses uniform eight probes to avoid forgetting. Final evaluation uses identical independent empirical best-of-eight routing for every method; seek learning gains by giving each skill productive states for training. Your chosen routes will also be assessed directly.
Cells indexed 0..7. Add 4 for a local tree geometric detour >3 extra moves vs direct table (else near), add 2 for hard remote timber, add 1 for hard ore. Hard=Manhattan distance plus 2 if initial wall obstructs >=6. No hidden enemy or changes in rules.
Your new capability demands are executable. Design up to three, all DIFFERENT skill names. For each choose skill, scope where, deadline due in ticks, extra reward 0..100 percent of chosen unit, and PPO actor practice weight 100..220 percent inside that scope. Weight tilts covered examples within one skill, no effect if scope all. Scope all/near/detour/hardwood/hardore refers to cells as above; early/late/long targets this skill's starting distance <=3/>3/>=5; walled checks that skill's direct wall. local has neither walled nor long examples. Base per tick: .45 distance progress, .3 facing change except table, +1 local completion, +.3 delivery, +.6 team success, -.04 active. Your additional goal contributes until deadline: navigate=.5 per distance progress; aim=.3 facing change (not table); acquire=+1 upon this skill's own completion; handoff=+1 actual transfer (table: craft, local: chop); finish=+1 team success; urgency=−.12 per active tick. A deadline too early may never pay. Use the action/credit facts, not just a count of which role fails most. Small networks may need rehearsal of a rare handoff even if immediate win rate is lower. Hypothesis and measurable prediction each <=35 words. No arbitrary executable code.
Paired 1024-game development evidence. For each cell: n, then sword wins for routes [s10,w10,s5,w5,l10,l4,r4,r7]. best is the greedy empirical schedule. single_gap is a naive diagnostic on this schedule: table missing with both supplies, harvest timber missing with no wood but stone & table, mining missing with table & wood, local tried and missed with no wood but table & stone. Counts may overlap. by_plan counts in order [at table by 6, timber by 6, ore by 6, local chopped by 6, ever at table, timber, ore, local chopped, wood given, stone given, sword, both supplies by 9 but no sword, mined but not transferred, timber harvested but no wood owned, wins rescued vs greedy schedule on same starts, losses vs greedy]. Table visits can end before crafting. Null evidence indicates a precommit. For future rounds without measurements anticipate learning, not just current scores. Independent engineering pilots suggest both producer and local skills can mature over 8-12 updates and request/arrival timing can then dominate."""
def ask(s,arm,r):
    label=compose(s,arm,r)
    d=root(s)
    p=d/'plans'/(label+'.json')
    folder=d/'calls'/label
    if p.exists():
        assert load(p)==load(folder/'accepted.json')['answer']
        return
    assert not (OUT/'sealed.json').exists()
    if arm=='open':assert not (d/'open1.json').exists()
    trace=[dict(index=0,measurements=load(d/'base.json')['card'])]
    for t in range(1,r):
        k=compose(s,arm,t)
        row=dict(index=t,decision=load(d/'plans'/(k+'.json')))
        row['measurements']=None
        if arm!='open':
            last=load(d/(k+'.json'))
            row['measurements']=last['card']
            row['realized_subgoal_support']=[l['hits']for l in last['ledger']]
        trace.append(row)
    payload=dict(next_round=r,trajectory=trace)
    prompt=CONTEXT+'\n'+json.dumps(payload,separators=(',',':'),sort_keys=True)
    sig=digest([MODEL,'high',prompt,schema])
    err=''
    for _ in range(5):
        target=folder/('try_%02d'%len(list(folder.glob('try_*'))))
        try:
            ans=request(prompt+err,schema,target,'codex',MODEL,timeout=260)
            receipt=load(target/'result.json')
            assert receipt['model_requested']==MODEL and receipt['model_reported'] in [None,MODEL] and receipt['effort']=='high' and receipt['status']=='complete'
            ds=ans['demands']
            if len({z['skill'] for z in ds})!=len(ds) or any((z['skill']=='local' and z['where'] in ('long','walled')) or (z['skill']=='table' and z['goal']=='aim') for z in ds):
                err='\nCorrect invalid output. Do not duplicate a skill, use aim on table, or walled/long on local.'
                raise ValueError('unexecutable demand')
            save_json(folder/'accepted.json',dict(signature=sig,attempt=target.name,answer=ans,receipt=receipt,payload=payload))
            save_json(p,ans)
            print(s,label,' '.join(ans['routes']),ans['blend'],[(z['skill'],z['goal']) for z in ds],flush=True)
            return
        except Exception as exc:
            print('retry',s,label,str(exc)[:140],flush=True)
            time.sleep(5)
    raise RuntimeError(str(folder))
def openplan(s):
    for t in range(1,5):ask(s,'open',t)
if __name__=='__main__':
    phase=sys.argv[1]
    with concurrent.futures.ThreadPoolExecutor(6)as pool:
        if phase=='open':list(pool.map(openplan,SEEDS))
        else:list(pool.map(lambda s:ask(s,phase[:-1],int(phase[-1])),SEEDS))
