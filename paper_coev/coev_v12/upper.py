"""Planner online only between rounds. Isolated, schema-checked, with resume on accepted inputs."""
import json
import os
import time
import threading
import subprocess
from paper_coev.coev_v9.upper import query
from paper_coev.coev_v10.upper import obj,choice,TEXT
from .contracts import (CREDIT,ANCHORS,TARGETS,OBS,METRICS,OPS,validate_task,validate_rules)
from paper_coev.coev_v10.upper import arr
from .common import DIR,read,digest,require,MODEL

LOCK=threading.Lock()
SLOTS=threading.Semaphore(4)
def route():
    with LOCK:
        for port in (7897,17897):
            v='http://127.0.0.1:'+str(port)
            p=subprocess.run(['curl','-qs','--max-time','6','--proxy',v,'-o','/dev/null','-w','%{http_code}',
                'https://chatgpt.com/backend-api/codex/models'],capture_output=True,text=True)
            if p.stdout in ['401','200','400']:
                for key in ('http_proxy','https_proxy','all_proxy'):
                    os.environ[key]=v
                    os.environ[key.upper()]=v
                return True
        return False

def infer(label,prompt,schema,verify=None,run="calls",replay=False):
    folder=DIR/run
    if (folder/label/'accepted.json').exists():
        return query(label,prompt,schema,verify,folder=folder)
    require(not replay and not (DIR/"test_lock.json").exists(),"cannot issue requests during audit or after sealing")
    with SLOTS:
        while True:
            if not route():
                print('waiting for local inference route',label,flush=True)
                time.sleep(40)
                continue
            try:return query(label,prompt,schema,verify,folder=folder)
            except RuntimeError:
                recent=sorted((folder/label).glob('attempt_*/rejection.json'),key=lambda p:p.stat().st_mtime)[-6:]
                if len(recent)!=6 or not all(is_transport(p) for p in recent):raise
                print('transport interruption; preserve original request',label,flush=True)
                time.sleep(45)

def is_transport(path):
    events=path.parent/'events.jsonl'
    err=read(path)['error'].lower()
    if events.exists():
        for line in events.read_text().splitlines():
            try:e=json.loads(line)
            except ValueError:continue
            if e.get('type')=='error':err+=' '+str(e.get('message','')).lower()
    return any(t in err for t in ('reconnecting','connection reset','transport','timed out','routing discovery','stream disconnected'))

def integer(lo,hi):return dict(type='integer',minimum=lo,maximum=hi)
def rule(keys=None):
    terms=arr(obj(x=choice(OBS),op=choice(OPS),v=dict(type='number',minimum=-1000,maximum=1000)),0,8)
    fields=dict(when=terms,until=terms,rank=choice(OBS),high=dict(type='boolean'),limit=integer(1,5),
          duration=integer(1,200),once=dict(type='boolean'),latch=dict(type='boolean'),
          anchor=choice(ANCHORS),target=choice(TARGETS))
    if keys is not None:fields.update(skill=choice(keys))
    return obj(**fields)

def task_schema():
    return obj(name=TEXT,gap=TEXT,feedback=TEXT,handoff=TEXT,falsifier=TEXT,
         sample=obj(layout=choice(['any','wide','tight']),**{k:integer(-1,5) for k in ['stalker','zealot','colossus']}),
         metric=choice(METRICS),rules=arr(rule(),1,5),reward=obj(**{k:integer(0,10) for k in CREDIT}))

def compact(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
CONTEXT="""Plan cooperative combat in SMACv2, Protoss random 5v5 difficulty 7. Maximize complete matches won under natural sampling. Offline between training rounds. JSON only. No tools. You have development evidence only. Frozen background is a team of learned base skills with routing. Each new ID is a fresh action-conditioned residual network initialized at the same base greedy policy. All old neural weights remain frozen. Unassigned units run the base on their actual state and previous commands. No predetermined roles, order of capabilities or required tactic. Different versions of the same idea, entirely new tasks, dropping or repurposing any learned option are all permitted. Direction must follow evidence, accounting for saves AND reversals, uncertainty in small strata, timing and teammates' cost. Distinguish assumptions, measured effects and predictions. Public ally observations, currently team-visible opponents, legal actions, previous commands only. No true cooldown. Legal opportunity or command does not mean hit, disappearance does not mean kill. 'wide' means reset ally diameter>6. Cells giant=any friendly Colossus, melee=at least 3 zealots if no giant, ranged=rest. 2s3z means two Stalkers three Zealots. Gains are paired at identical starts. Role windows start at first takeover before that action. Local positive paired differences in the metric favor the new skill, not necessarily the team. Examples are illustrative. Never report unobserved results.
"""
LANGUAGE="""Programs consist of ordered rules, re-evaluated each step, first assignment wins per living ally. Multiple rules can use one network with different assignments and goals. Several networks can run concurrently on distinct units. Each rule acts on individual allies passing ALL when comparisons (empty always). until excludes a unit when ALL its conditions hold (empty never). latch true keeps a previously assigned unit even if when turns false; once true permanently closes its episode for that unit on exit by until or failed nonlatched when. A temporary interruption by a higher rule does not consume its budget. Duration caps the actual assigned steps per unit and rule across entries. Take up to limit unassigned eligible members, ranked by rank descending if high else ascending. Ties by slot. A lower rule can take over immediately. Express OR with separate rules. Empty deployment means base. Numeric tests use = for equality, booleans 0/1.
Reset: diameter, stalkers, zealots, giants. Team live: t, alive, radius=max distance to centroid, exposed=count ranged near enemy (<.5 sight), shooters=number with legal attack, joint=max number with same legal target, minhp=min friendly vitality, seen=enemy visible count, splash=visible enemy giant, weak=any visible enemy <=.40 vitality, contact_age=-1 until first enemy seen then elapsed steps. Self: type 0/1/2 stalker/zealot/giant; hp=mean health and shield fractions; danger=nearest seen enemy distance in sight units (2 if none, smaller is closer); ready=can attack; edge=ranged almost in range; last_attack, has_shot and attack_age describe attack COMMANDS only (999 if none); alone=nearest ally at least 4 away; offset=distance to team centroid; nearest_ally=distance; previous=last controlling network id (0 base); age=prior steps controlled by this rule; slotdist=distance to this rule's fixed formation slot (rear if not fixed); attacked_by_peers=number of prior team attack commands at targets now in own reach; recent_loss=last vitality drop.
Anchor is a movement feature and potential, not an order. rear/back/median/forward = fixed staggered formation near second backmost/backmost/median/frontmost starting x, melee slightly ahead; initial=own start; center=live centroid; isolated/hurt/threatened/healthy/nearest_friend/attackers=ally landmarks; hold=current position; outward=away from centroid; away=away from nearest visible enemy; goal/nearest_enemy=toward target or nearest; missing landmarks fallback center. Target prioritizes legal then visible enemy by shared reach, weak vitality, splash giant, near distance, threat to forward pressured ally, consensus with last commands or none. No script directly chooses actions.
"""
REQUEST="""Invent one trainable capability or a better version of an earlier one from the highest-value opportunity you discover. All results are relevant: successful coordination to generalize, unexpected behavior, underused opportunities, unchanged outcomes with different paths, reversals, near wins, losses or new coalitions. You are free to lead with any hypothesis. Name the affected units, missing behavior, partners, exit, next duty and a falsifier. Refer to concrete supplied cases or paired strata. Explain why changing deployment alone is insufficient or where training is speculative. Forecast when evidence is absent. When present, identify what the preceding successful OR failed capability changed about your diagnosis; you may refine a previous skill, substitute or complement it. No fixed skill menu. A historical separate controller benefited from managing exposure, coordinated movement and maintaining fire. It had extra information, so use this as hypotheses only. All rules in this task train the SAME new policy and have priority over background partners. Design learnable coverage in either initial or replanned teams. Avoid relying on previous nonzero skill IDs for the only trigger, since some training teams have only base. Sample exact friendly type counts with -1 for unrestricted, 4/8 streams target counts+layout, 2 layout only, 2 natural. Use feasible combinations. All streams fall back to natural on scarcity. Choose one paired +8 test: cohesion smaller radius without extra casualties; survival vitality of initial assigned units; protection vitality of others; readiness shooters; focus common legal shooters; spacing fewer exposed ranged without extra deaths; trade visible HP balance. Full joint wins always evaluated.
Shape PPO in addition to delayed native team reward. Weights 0..10: approach actual motion toward anchor at current step, close/separate toward/away from nearest visible enemy, cohere toward center, spacing away from closest ally, protect penalizes own loss, allies penalizes others' loss, trade credits continuously visible enemy loss split among units commanding that enemy, focus adds such credit if the target matches, opportunity change of own attack legality, joint change of team common target reach. No immediate reward for issuing commands. Use concise output.
"""
REPLAN="""Propose TWO complete ordered deployments p and q for this exact library. Both are tested on common starts against retaining the incumbent, base, new alone, giving new priority (overlay), and adding new below existing rules (backfill). Old rules are NOT inherited implicitly. You can change older assignments, triggers, timing, exits, targets, anchors, priority and domains. Reuse successful roles, specialize, retire or revive previously unhelpful ones in a changed context, or propose an entirely different combination. Test how new capabilities may let former partners change duties. Preserve a strong incumbent where warranted. Predictions are hypotheses, not facts. State why the proposed changes should help and how they could fail. Use only the given learned IDs, rules execute as given. Keep the programs concise.
"""
CHOOSE="""Choose one actual measured deployment. No mixing across cases. Maximize expected whole-game wins by evaluating candidate vs incumbent, alternate combinations, domain consistency, rescues, harms and uncertainty. Use unit evidence for side effects but avoid treating a local metric as a win. Ties and weak evidence favor stability. Identify whether an earlier assignment should be replaced or retained and why, what the prior skill interaction appears to be, what remains uncertain, and which new possibility of this actual team, including skills emergent in wins, merits further investigation. Express uncertainty without inventing measurements. Keep responses concise.
"""
def demand(label,ctx,replay=False,run='calls'):
    return infer(label,CONTEXT+LANGUAGE+REQUEST+compact(ctx),task_schema(),validate_task,run=run,replay=replay)

def propose(label,ctx,ids,replay=False,run='calls'):
    program=arr(rule(ids),0,10)
    schema=obj(diagnosis=TEXT,interaction=TEXT,risks=TEXT,p=program,q=program)
    def validate(a):
        for k in ('p','q'):validate_rules(a[k])
    return infer(label,CONTEXT+LANGUAGE+REPLAN+compact(ctx),schema,validate,run=run,replay=replay)

def choose(label,ctx,options,replay=False,run='calls'):
    schema=obj(choice=choice(options),evidence=TEXT,role_change=TEXT,interaction=TEXT,next_gap=TEXT)
    return infer(label,CONTEXT+LANGUAGE+CHOOSE+compact(ctx),schema,run=run,replay=replay)

SURVEY="""Inspect this trajectory index as a scientist. You decide what is worth reading closely next. No prescribed outcome, role or failure category. Discover repeatable strengths, weak signals, obscure team patterns, changed cooperation or opportunities for new coordination from ANY games. Past losses are only one possible starting point. You may contrast matched game indices across deployments on the same panel. Training episodes are exploratory and not paired. Form your own hypotheses. Ask for up to four complete public trajectories by zero-based index and source from the attached catalog, matching exact valid bounds. Your requests will be answered before the next decision. Explain why these examples are informative and what alternatives might explain them. No tools or code.
"""
def survey(label,ctx,sizes,replay=False,run='calls'):
    schema=obj(observations=TEXT,hypotheses=TEXT,selection=TEXT,
        requests=arr(obj(source=choice(sorted(sizes)),index=integer(0,max(sizes.values())-1)),1,4))
    def check(ans):
        for q in ans['requests']:
            require(type(q['index']) is int and q['index']<sizes[q['source']],f"index out of range; sizes {sizes}")
    return infer(label,CONTEXT+SURVEY+compact(dict(ctx,source_lengths=sizes)),schema,check,run=run,replay=replay)

if __name__=='__main__':
    # Schema and CLI compatibility only. No study cases, networks or model suggestions reused.
    t=demand('model',dict(stage='Synthetic API check only. No observations. State a hypothetical forecast.'),run='preflight')
    p=propose('schema_program',dict(stage='API check, hypothetical, no observations',tasks={'1':t}),'1',run='preflight')
    print('Transport and schema OK',MODEL,digest([t,p]))

