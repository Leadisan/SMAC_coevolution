"""Structured, offline, tool-free GPT proposals with identical historical evidence in each arm."""
import json
from paper_coev.coev_v9.upper import query
from .common import DIR,require,read,digest
from .contracts import WEIGHTS,GUIDES,EVENTS,TARGETS,PARTNERS,CELLS
from .evidence import alternatives

def obj(**kw):return dict(type='object',properties=kw,required=list(kw),additionalProperties=False)
def choice(values):return dict(type='string',enum=list(values))
def arr(items,low,high):return dict(type='array',items=items,minItems=low,maxItems=high)
TEXT=dict(type='string',minLength=6,maxLength=850)
SCOPE=dict(arr(choice(CELLS),1,4),uniqueItems=True)
GUIDE=choice(['inherit',*GUIDES])
CONTEXT="""Plan SMACv2 Protoss team play. Only JSON, no tools. You are the frozen upper planner. Only public observations and development evidence are available. Maximize complete matches won. No individual time-step commands.
Old rule study, independent historical natural starts: k_kiteafter saved 91 but lost 52 versus s2_len64. All 39 net saves occurred with opening diameter >6 (no friendly giant +27, with giant +12), zero net on tighter openings. Treat as hypotheses, not transferable performance. Ideas: maintain fire while moving to muster, explore STOP at the edge of attack range, after formation switch to kiting and coordinated fire. Protect a front zealot before health collapses, avoid exposing the only Colossus, rotate roles with four left, preserve vitality for later trades. Blind advance, universal rescue or silencing ready helpers can harm the team. You do NOT observe cooldown. Legal attack is not proof of firing. Enemy disappearing is not proof of death.
Cells are observable at reset. spread means pair diameter >5, melee means >=3 Zealots. wide (>6) is separately measured. Legacy K_base normally regroups if widely scattered, advances otherwise, then peels a pressured ranged ally, spreads against splash or screens with melee and kites with ranged. Guides inherit this current assignment or override a role using an old skill. Focus aims at low vitality, advance closest, screen frontline, meet isolated ally, rally centroid, peel away from pressure, space spread, splash focus enemy giant. The option learns corrections to movements and attack target logits for both roles; parent matches the exact role, timing, guide and goals without these corrections. Every unassigned unit retains background duties.
An event names the lead. contact=nearest at first contact (up to 15 steps), shared_target=healthiest able to share a legal target, wounded=lowest vitality (<.76) under threat, isolated=most separated ally (>=4 from nearest), clump=front ally under team crowding, dive=pressured ranged ally, midfight=closest after contact, cleanup=closest with 2-3 alive, pre_spread=furthest pre-contact on scattered team, fire_edge=ranged ally seeing a nearby enemy without legal attack, march_fire=front at wide start with live radius >3.5 and enemy visible, formed=front at wide start with radius <=3.5 or two shooters available, giant_cover=frontmost threatened Colossus, four_left=front with four survivors, front_guard=exposed zealot. Events require two live allies. Per-cell opportunity counts are [games in which entry was feasible, losses among those games]. A single active team option plus background. Lead and helpers bound at entry. Absent requested type falls back to nearest. Selected enemy stays locked while visible to team. reachable maximizes legal joint attacks, danger closest to lead. Stop on lead death, all helpers dead, horizon or terminal. At halfway sustain, release helpers to background, or both roles switch to finishing guide. A repeated option has a 4-step cooldown.
A score window covers the first activation. Health and casualties include the next 4 steps after handover. Positive score differences and positive team_hp_delta favor the option. Negative group_loss and partner_deaths favor the option. Only paired team wins establish team gain. Tiny counts are noisy.
"""
def demand(label,ctx):
    cells=ctx['diagnosis']['cells']
    valid=[k for k,n in alternatives(cells,CELLS).items() if n>=32]
    require(valid,'no executable event')
    schema=obj(name=dict(type='string',minLength=3,maxLength=45),gap=TEXT,feedback_used=TEXT,
               expected_role_change=TEXT,falsifier=TEXT,event=choice(valid),cells=SCOPE,
               partners=choice(PARTNERS),target=choice(TARGETS),lead_guide=GUIDE,helper_guide=GUIDE,
               duration=dict(type='integer',enum=[8,12,16]),handover=choice(['sustain','release_helpers','finish']),
               reward=obj(**{k:dict(type='integer',minimum=0,maximum=8) for k in WEIGHTS}))
    prompt=CONTEXT+"""Design ONE missing cooperative ability, with a concrete subject, partner(s), opportunity cost and observable handover. Give a testable reason why the old skills under the same assignments should fail. Explain which specific measured evidence changed this demand or, without new evidence, mark it as a forecast. Target at least 32 games total across chosen cells for the chosen event. Consider earlier counterexamples; avoid duplicate tasks. Choose integer relative reward weights (0..8, at least 2 positive): protect = continuous lead and helper vitality and deaths, damage = continuously visible damage on commanded enemies, rendezvous = fixed pair closing, spacing = increase close spacing, crossfire = damage on jointly commanded target, reentry = damage when lead rejoins attacks in second half. Always receive delayed native team return. Aim for complementarity with the deployed policies and broad feasible entry rather than a narrow trigger.
""" + json.dumps(ctx,sort_keys=True)
    def verify(x):
        require(alternatives(cells,x['cells'])[x['event']]>=32,'need >=32 opportunities, expand cells or choose more common event')
        require(sum(w>0 for w in x['reward'].values())>=2,'use at least two reward components')
        for t in ctx['tasks'].values():
            require(any(x[k]!=t[k] for k in ['event','partners','target','lead_guide','helper_guide','duration','handover'])
                    or set(t['cells'])!=set(x['cells']),'duplicate skill')
    return query('demand_'+label,prompt,schema,verify,folder=DIR/'calls')

def replan(label,ctx):
    cards=ctx['cards']
    item=obj(skill=choice(cards),cells=SCOPE,use=choice(['learned','parent']),frequency=choice(['once','repeat']))
    role=obj(cells=SCOPE,phase=choice(['any','pre_contact','first_contact','mid_battle','endgame_low_count']),
             melee=GUIDE,ranged=GUIDE)
    schema=obj(evidence=TEXT,opportunity_cost=TEXT,next_gap=TEXT,
        candidates=arr(obj(reason=TEXT,layers=arr(item,0,len(cards)),background=arr(role,0,3)),3,3))
    allowed=[k for k,v in cards.items() if v['admitted']]
    prompt=CONTEXT+"""Generate THREE distinct complete team deployments. Include a focused intervention where data support it, an alternative role allocation or timing, and a substantially different tactic. Retaining, narrowing or withdrawing earlier skills is allowed. No need to force a new skill. Explain when an ally can be released to do something else and give a specific remaining bottleneck.
Layers are ordered by entry priority, each skill at most once. Each layer must use a subset of that task's cells. 'parent' keeps the option roles and timing but uses old actions. 'learned' requires admission. If no learned options are allowed, only propose parent layers and/or background changes. Background rules apply first match to all non-option allies, or to a guide marked inherit. Empty background retains K_base. Avoid suppressing a needed emergency response. 'any' last. The comparison to the prior plan includes the role changes, comparison to parent isolates the learned execution. Consider saves AND reversals. Comparative counts on repeated development cases are exploratory.
Allowed learned ids: """+json.dumps(allowed)+'\n'+json.dumps(ctx,sort_keys=True)
    def verify(ans):
        unique=set()
        for c in ans['candidates']:
            keys=set()
            for l in c['layers']:
                k=l['skill']
                require(k not in keys,'duplicate option id')
                keys.add(k)
                require(set(l['cells'])<=set(ctx['tasks'][k]['cells']),f"outside {k} training scope, allowed: {ctx['tasks'][k]['cells']}")
                require(l['use']=='parent' or k in allowed,'unadmitted learned option. Allowed learned '+str(allowed))
            unique.add(digest([c['layers'],c['background']]))
        require(len(unique)==3,'propose three distinct deployments')
    return query('replan_'+label,prompt,schema,verify,folder=DIR/'calls')

if __name__=='__main__':
    a=query('model', 'Runtime availability check for a local SMACv2 experiment. No tools. Reply in the required schema.',
        obj(status=choice(['ready'])),folder=DIR/'preflight')
    print(a)
