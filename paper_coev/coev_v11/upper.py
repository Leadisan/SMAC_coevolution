"""Planner online only between rounds. Isolated, schema-checked, with resume on accepted inputs."""
import json
import os
import time
import threading
import subprocess
from paper_coev.coev_v9.upper import query
from paper_coev.coev_v10.upper import obj,choice,TEXT
from .contracts import WEIGHTS,CELLS
from .common import DIR,read,digest,require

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

def infer(label,prompt,schema,verify=None,run='calls'):
    folder=DIR/run
    if (folder/label/'accepted.json').exists():
        return query(label,prompt,schema,verify,folder=folder)
    with SLOTS:
        while True:
            if not route():
                print('waiting for local inference route',label,flush=True)
                time.sleep(40)
                continue
            try:return query(label,prompt,schema,verify,folder=folder)
            except RuntimeError:
                recent=sorted((folder/label).glob('attempt_*/rejection.json'),key=lambda p:p.stat().st_mtime)[-6:]
                if not recent or not all(any(t in read(p)['error'].lower() for t in
                    ['reconnect','connection','transport','timed out','routing discovery','stream disconnected']) for p in recent):raise
                time.sleep(25)

CONTEXT="""You are the frozen upper team planner, offline between rounds of SMACv2 Protoss 5v5, difficulty 7. No tools. Return JSON. Only development records, no test evidence. Maximize whole-match wins on the natural distribution. A skill is a learned residual over a frozen team controller. Unassigned allies retain the same controller on real observations and last actions. Only the current skill trains. Deployment may be completely different from the training scope. Use health, public relative positions, legal attacks and commands as evidence, never infer a kill from disappearance, cooldown or an actual shot from a command.
Cells wide (initial allied diameter over 6) or tight, giant (any Colossus), melee (>=3 zealots, no giant), ranged (remainder). 2s3z is two Stalkers, three Zealots. 3s2z reverses the counts. Historical rule controller gained 39 in 2000 paired games from revised kiting, all on wide openings. Only transfer hypotheses: rally to rear, avoid silencing early shots, hold at edge, guard before death and attack a shared enemy. That controller used extra information. All decisions here rely on the reported public features.
M starts on wide layouts only. It learns to gather to fixed slots with a zealot row ahead of ranged, preserve vitality and fire en route. F controls front zealots. R controls ranged allies including giants. F and R run in parallel where eligible and yield to M while it controls the ally. Retained skills can help or hurt the team and change the value of others. 'Base' uses none. Choose the new gap by analyzing paired saves AND reversals, roles, time of first loss, contact risks, possible handovers, exposure, coverage and opportunity cost. Sparse cells are uncertain. Current is the actual adopted policy. A means attack command count only. At t=8,16,24 a shorter game uses its terminal snapshot. Do not describe invented measurements.
"""
def demand(label,ctx,available):
    is_m=available==['M']
    fields=dict(skill=choice(available),name=TEXT,gap=TEXT,feedback=TEXT,handoff=TEXT,falsifier=TEXT,
        layout=choice(['wide'] if is_m else ['wide','tight','both']),
        roster=choice(['2s3z','3s2z','giant','mixed']),target=choice(['shared','weak','near','splash']),
        duration=dict(type='integer',enum=[20,26,32] if is_m else [12,24,40,72]),
        reward=obj(**{k:dict(type='integer',minimum=0,maximum=8) for k in WEIGHTS}))
    if is_m:
        fields.update(anchor=choice(['rear','median','back']),wait=dict(type='integer',enum=[3,6,9]),
            release=choice(['shooters','together']),handover=dict(type='integer',enum=[1,2,3]))
    else:fields.update(coverage=choice(['all','exposed','ready']),trigger=choice(['contact','engaged','pressure']))
    prompt=CONTEXT+"""Design one testable missing team ability. The curriculum oversamples the selected layout + exact roster in 4/8 workers, that layout with random rosters in another 2, and natural starts in 2. Mixed means unrestricted. Name a concrete handoff and an observable falsifier. Identify measured evidence that changed this request, or mark it as a forecast if new feedback is unavailable. Duration limits the active window. Select a priority among legally reachable targets: shared maximizes joint reach, weak favors low vitality, near is closest, splash favors a visible Colossus. Weights 0..8 are actual immediate shaping coefficients in addition to delayed team reward: progress for M approaches slots, F closes to engage when unable to attack, R creates distance after a close attack command. fire favors legal attacks, protect penalizes own loss, focus rewards the selected attack target, trade rewards continuously visible damage on the commanded target as a proxy, without causal attribution. Use at least 2 positive weights.
"""
    if is_m:prompt+="""For this initial shared exploration choose M. Prioritize progress (>=5). Rear, back and median set the second rearmost, rearmost and median friendly x, all near median y. Hold until gathered and either wait steps elapsed in formation or handover allies can attack. Release shooters near their slots immediately, or keep the group together until handover. Choose tradeoffs for the measured losses.\n"""
    else:prompt+="""Choose the next role using the observed or forecast team gap. F and R start at first eligible contact (enemy visible), engaged (any friendly attack is legal), or pressure (own group sees a nearby enemy at <=72% sight). Coverage all takes the whole given role group, exposed requires an enemy within 84% sight, ready takes only those able to attack or ranged near the edge. Allow enough coverage for learning.\n"""
    def check(a):
        require(sum(w>0 for w in a['reward'].values())>=2,'at least two positive rewards')
        if is_m:require(a['reward']['progress']>=5,'M needs progress >=5')
    return infer(label,prompt+json.dumps(ctx,sort_keys=True),obj(**fields),check)

def replan(label,ctx,options):
    schema=obj(deploy=obj(**{c:choice([k or 'base' for k in options if not (c.startswith('tight') and 'M' in k)]) for c in CELLS}),
               reason=TEXT,role_change=TEXT,changed_interaction=TEXT,next_gap=TEXT)
    prompt=CONTEXT+"""Replan all six observable opening domains, checking both previously useful and unused combinations. Each code includes all its named skills; base reverts to the initial controller. M cannot run on tight openings. Each combination was measured on identical openings. The unit probe tests adding the new skill to current in all applicable cells. Its independent panel is distinct from exploration. An option with a poor standalone effect may be useful with different partners. Discard, narrow, or redeploy earlier skills as needed. Do not assume an interaction solely because a combination improved. Refer to measured paired differences and flag uncertainty. Favor changes supported by multiple cases, coherent domains or pooled patterns. Break noisy ties by retaining the incumbent. Give the next concrete failure to investigate. You select one deployable plan. There is no automated best-of-test selection.
"""
    return infer(label,prompt+json.dumps(ctx,sort_keys=True),schema)

if __name__=='__main__':
    print(infer('model','Runtime check for a cooperative SMACv2 research experiment. No tools. Return the required JSON.',
          obj(status=choice(['ready'])),run='preflight'))
