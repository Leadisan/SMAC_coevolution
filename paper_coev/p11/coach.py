from features import *
from paper_coev.protocol import digest
from paper_coev.coev_v5.llm_driver import request
import concurrent.futures,threading,collections
MODEL='gpt-6.3-astra'
def obj(**props):return dict(type='object',properties=props,required=list(props),additionalProperties=False)
st=dict(type='string')
from evidence import *
st=dict(type='string')
candidate=obj(name=st,purpose=st,gate=st,features=dict(type='array',items=st,minItems=4,maxItems=4),reward=st,success=st)
def schema_for(p):
    spec=dict(diagnosis=st,dependency=st,counterexample=st,candidates=dict(type='array',items=candidate,minItems=3,maxItems=3))
    if p!='I':spec['deploy']=obj(name=st,gate=st,scale=st,reason=st)
    return obj(**spec)
GUIDE="""Design a field experiment. Use your game knowledge plus team evidence to discover an overlooked, learnable coordination bottleneck. Output strict JSON. No tools.
Propose exactly THREE competing, mechanistically DISTINCT abilities in descending expected marginal whole-game wins. Each should differ from the rest and the library in what decision changes (different timing, who benefits, beneficiary/target or a different action tradeoff). Avoid another clone of generic rescue, retreat or focus fire. A synonym, sign flip or threshold tweak alone adds nothing. No prescribed skill categories. Read both wins and losses. Predict an intermediate state, observable tests of success AND a case where the change would hurt. Expose assumptions and uncertainty, no causal claims from correlations. Diagnosis, dependency, counterexample <=38 words each. Each purpose <=25 words, explain who does what after which opportunity. Give unique short names.
Each candidate needs a locally observable state gate for when to call it, not time alone, and EXACTLY four compact action-dependent basis features each using a candidate variable. Target common decisions where alternatives exist. Within a gate PPO learns signed contextual weights starting at zero (1.5*tanh) on these clipped [-1,1] features, added to action logits. Supply an action-dependent reward with a positive/negative contrast, bounded to [-1,1], avoid farming or rewarding delay. All gated rewards combined then clipped and scaled by .08 added to native team reward. success is an observable action predicate used for diagnostics only. We train one proposal by rank plus legal action coverage and feature novelty beyond the existing bank.
Python numeric expressions only. Allowed + - * comparisons < <= == != >= > and or not, parentheses, min max abs sign where(condition,x,y). No division, indexing, calls beyond these or privileged inputs. Gate and scale use only state variables. Reward, success and features use candidate variables too. No future information.
"""
FMT="""Aggregates use 32 paired games. Initial disabled removes all learned skill logits, updated disabled removes just the first-round addition. Same neural weights and fixed tactic priorities within each pair. Rows = [N,wins,frontAttackLegalBeforeRear,rearAttackLegal,firstKillStrictlyBeforeRear,allAliveAtRear,allAliveAtRearAndWon,atMostThreeAliveAtRear,threeShareTargetWithinSixTicksFromRear,leadAliveAtRear,allAliveAtStartOfFirstKillTick]. Rear = first time any ally can legally attack a member of the initially distant enemy group. S or Z is lead type. same/opp refer to direction of distant enemy offset vs friendly rear offset. skillUse per name = [active agent ticks, greedy flips when skill removed on same state]. examples = [layoutIndex,win,disabledWin,leadSlot,frontEnemyIndices0to4,eventTimes,disabledEventTimes,firstActionDisagreement,trace]. Event times: first legal front attack, rear, first kill, first observed loss; -1 absent. Disagreement: tick,slot,action,disabledAction,stalker,friends,foes,shoot,hp,shield,ex,ey,ax,ay. Trace row: tick,alive,shooters,5 actions,cumulative kills after. Group labels and team diagnostics are NEVER policy inputs.
"""
def context(s,p):
    d=path(s);b=read(d/'B.json')
    lib=b['bank']+(read(d/'I.plan.json')['invent']if p!='I'else [])
    return d,lib,b['tactics'],'I'if p=='F'else 'B'
def prompt(s,p):
    d,lib,tac,obs=context(s,p)
    pack=dict(initial=evidence(d,'B'),library=lib,standingTactics=tac)
    if p=='I':
        task="First round. Discover alternative foundational decisions that may unlock better later coordination opportunities. Explain what an existing skill already enables and a new state you would try to reach. Deployment of existing skills stays unchanged."
    else:
        pack['firstRoundAddition']=read(d/'I.plan.json')['invent']
        task="""Next round. Reason about the opportunities created, missed or devalued by the first-round ability and what team decision to learn next as a consequence. Seek a downstream conversion, including when a teammate should change behavior. Predict the effect if the first-round ability were removed. Also redeploy ONE existing library skill (can be the first-round skill) by exact name. Replace its deployment gate and numeric scale [0,2] using only local state. Preserve other useful contexts. Its training gate and other tactics including any independent priority stay fixed. Explain the tradeoff in <=25 words. This deployment must be usable with ANY of your three proposals."""
        if obs=='I':
            task+=" You have paired post-training updated evidence. Quantify reach and conversion changes and distinguish single-head effects from shared PPO."
            pack['updated']=evidence(d,'I')
        else: task+=" Precommit this follow-up before first-round training. Use initial evidence and planned first addition, whose actual performance is unknown."
    return GUIDE+task+'\n'+(S/'task.txt').read_text()+FMT+json.dumps(pack,sort_keys=True,separators=(',',':'))

def redeploy(tac,change):
    if not change:return tac
    n=change['name']
    return dict(tac,**{k:[v for v in tac[k] if v['name']!=n]+[{'name':n,h:change[h]}]for k,h in [('route','scale'),('revise_gate','gate')]})

def accept(s,p,ans):
    d,bank,tac,obs=context(s,p)
    _,q=local(d,obs+'full')
    av=q['av'];args=fields(q)
    state,act=compute(*args[:4]);state['lead']=args[-1][:,:,None].astype('f')
    names={h['name'] for h in bank}
    change=ans.get('deploy');err=None
    try:
        if change:
            assert change['name'] in names
            for v in ['gate','scale']:np.broadcast_to(expr(change[v],state),av[:,:,:1].shape)
            validate(bank,redeploy(tac,change))
            signals(bank,*args,redeploy(tac,change))
    except Exception as e:
        change=None;err=repr(e)[:100]
    base=center(signals(bank,*args,tac)[0],av)
    inv=np.linalg.pinv(base.T@base,rcond=1e-8)
    scores=[]
    for i,h in enumerate(ans['candidates']):
        try:
            assert h['name'].strip()==h['name'] and h['name'] not in names
            validate(extend(bank,dict(invent=[h])),tac)
            for field in ['success','reward']:
                assert any(isinstance(z,ast.Name) and z.id in act for z in ast.walk(parse(h[field]))),field
                np.broadcast_to(expr(h[field],{**state,**act}),av.shape)
            b,bonus,ev,_=signals([h],*args,blank())
            y=center(b[...,:-1],av);g=ev[0][...,1]
            hits=int(g.sum());games=int(np.unique(q['ep'][g.any(1)]).size)
            rewardhits=int((np.ptp(np.where(av,bonus,0),axis=2)[g]>1e-6).sum())
            assert hits>0 and rewardhits>0 and np.linalg.norm(center(bonus[...,None],av))>1e-5,'no distinct action/reward'
            cross=base.T@y
            novelty=float(np.clip(1-np.sum(cross*(inv@cross))/np.sum(y*y),0,1))
            coverage=min(1,hits/128)*min(1,games/16)
            score=0.40*(1-i/2)+0.30*coverage+0.30*novelty
            scores.append(dict(i=i,score=score,novelty=novelty,hits=hits,games=games,rewardhits=rewardhits))
        except Exception as e:scores.append(dict(i=i,score=-1,error=repr(e)[:128]))
    pick=max(scores,key=lambda a:a['score'])
    ok=pick['score']>=0
    return dict(invent=[ans['candidates'][pick['i']]] if ok else [],pick=pick['i'] if ok else None,scores=scores,change=change,change_error=err)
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
            try:ans=request(body,schema_for(p),folder,'codex',MODEL,timeout=800)
            except Exception as e:
                print('failed',s,p,j,type(e).__name__,str(e)[:100],flush=True)
                if j or (folder/'response.json').exists():raise
                time.sleep(30);continue
        m=read(folder/'result.json')
        assert m['status']=='complete' and m['model_requested']==MODEL and m['model_reported']in [MODEL,None] and m['effort']=='high'
        assert (folder/'prompt.txt').read_text()==body and digest(ans)==m['response_sha256']
        y=accept(s,p,ans)
        save(to,dict(**y,attempt=j,receipt=sha(folder/'result.json'),raw=digest(ans)))
        print('ok',s,p,y['pick'],[v['name']for v in y['invent']],y['change_error'],m['usage']['input_tokens'],m['usage']['output_tokens'],time.time(),flush=True)
        return
    raise RuntimeError(str(folder))
def run():
    todo=[(s,p)for p in ['I','F','S']for s in SEEDS]
    jobs={};start=time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=12)as pool:
        while todo or jobs:
            assert time.time()-start<14400
            for task,f in list(jobs.items()):
                if f.done():f.result();del jobs[task]
            for s,p in todo.copy():
                if (path(s)/(p+'.plan.json')).exists():todo.remove((s,p));continue
                if not (path(s)/('I.diag.json' if p=='F' else 'B.diag.json')).exists():continue
                if p!='I' and not (path(s)/'I.plan.json').exists():continue
                if len(jobs)>=(2 if not list(Z.glob('3*/*.plan.json')) else 12):break
                if len(list(Z.glob('3*/calls/*/0/request.json')))>=2 and not list(Z.glob('3*/*.plan.json')):break
                jobs[s,p]=pool.submit(plan,s,p);todo.remove((s,p))
            time.sleep(2)
    print('complete',time.time())
if __name__=='__main__':run()
