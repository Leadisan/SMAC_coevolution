from common import *
from paper_coev.coev_v5.llm_driver import request
import concurrent.futures,sys,os,time
MODEL='gpt-6.3-astra'
def option(items):
    return dict(type='string',enum=items)
def obj(fields):
    return dict(type='object',properties=fields,required=list(fields),additionalProperties=False)
CONTEXT="""You are the tactical planner for a real three-agent Craftax-Coop controlled benchmark. No tools. Output JSON only. Maximize the chance that a warrior completes a stone sword within 10 ticks on unseen randomized local plots. You know all recipes and all future tasks. Each agent has an independent learned MLP skill. Warrior (table) must move within Chebyshev radius one of the table. Forager (timber) must navigate to the tree, face it and DO. Miner (quarry) starts with a wooden pickaxe and must navigate to stone, face it and DO. One native wall sometimes obstructs each approach. No help moving between plots. Warriors must sequentially request wood and stone (only one live request, expires after ten ticks), suppliers use the old GIVE skill when both ready and requested, regardless of distance. Request takes effect after the give phase of that tick. Warrior can walk while a request is pending and crafts the first tick at table with both goods. Changing the order/time of requests reallocates waiting and movement.
Plans stone_first and wood_first issue the named request immediately, wait for delivery and then request missing material. The corresponding _cycle starts the same way but switches preference once at tick 6 if both still missing. table_stone and table_wood walk to the table before starting requests in the specified order. No teleport, inventory injection or scripted gathering. Use the plan both for practicing the skill(s) with partners and as your proposed handoff tactic. Each arm may choose its best of six final schedules by identical measured development success after training.
Each evaluation row covers 1024 matched dev games, deterministic actions. events and by_tick6 are counts in order [warrior at table,wood harvested,stone mined,sword complete,wood received,stone received]. missing_only counts lack of exactly one local prerequisite [table,timber,quarry] despite both others. wall_fail counts local failures on obstructed approaches in that order. missed_transfer counts production but no delivery for [wood,stone]. These are not exclusive causal effects.
PPO reward coefficients for [distance progress, becoming oriented to a producer target, local goal reached, role handoff (or warrior crafting), team sword completion, cost per active tick] are """+json.dumps(REWARDS)+""". Actions at deployment are greedy. There is uncertain skill improvement between updates. On independent engineering pilots with mixed orders, after two joint updates, suppliers typically reached about 20-60% each, after six about 30-70%; table typically 60-85%; learning curves can cross. Prefer useful team gains over any proxy. Give a concrete short reason (max 60 words) using evidence, and one expected measurable effect. No bonus for changing the plan or role."""
def task(seed,phase):
    d=seedpath(seed)
    f=d/(phase+'.json')
    payload={'start_after_two_joint_updates':load(d/'base.json')['dev']}
    props=dict(plan=option(PLANS),reward=option(list(REWARDS)),reason={'type':'string'},prediction={'type':'string'})
    if phase=='r1':
        note="""Select the next common joint training demand: 4 batches of 1024 episodes updating all 3 roles simultaneously for coordinated production and delivery. Choose its shared shaping profile and schedule. One later round will specialize one role."""
    else:
        note="""Choose ONE role to specialize with PPO for four batches of 1024 games, holding both teammates fixed. Choose a concrete skill demand, its reward profile and a schedule to coordinate it with the other two skills. Account for the common joint round. If its measurements are unavailable, anticipate its effects using the same task knowledge. You may keep the same tactic. If present, use the actual measured bottleneck."""
        props.update(focus=option(ROLES),skill_demand={'type':'string'})
        payload.update(joint_round_spec=load(d/'r1.json'),after_four_further_joint_updates=load(d/'joint.json')['dev'] if phase=='feedback_choice' else None)
    prompt=CONTEXT+'\n'+note+'\n'+json.dumps(payload,sort_keys=True)
    schema=obj(props)
    sig=digest([MODEL,'high',prompt,schema])
    call=d/'calls'/phase
    if f.exists():
        acc=load(call/'accepted.json')
        assert acc['signature']==sig and acc['answer']==load(f)
        return
    assert not (OUT/'sealed.json').exists()
    if phase!='feedback_choice':assert not (d/'joint.json').exists()
    for trial in range(4):
        dest=call/('try_%02d'%len(list(call.glob('try_*'))))
        try:
            ans=request(prompt,schema,dest,'codex',MODEL,timeout=240)
            receipt=load(dest/'result.json')
            assert receipt['model_requested']==MODEL and receipt['model_reported'] in [None,MODEL]
            assert receipt['status']=='complete' and receipt['effort']=='high'
            save_json(call/'accepted.json',dict(signature=sig,attempt=dest.name,answer=ans,receipt=receipt))
            save_json(f,ans)
            print(seed,phase,ans,flush=True)
            return
        except Exception as err:
            print('retry',seed,phase,repr(err),flush=True)
            time.sleep(4)
    raise RuntimeError('no accepted answer')
def plan(seed):
    for name in sys.argv[1:]:
        task(seed,name)
if __name__=='__main__':
    verify()
    with concurrent.futures.ThreadPoolExecutor(4) as ex:list(ex.map(plan,SEEDS))
