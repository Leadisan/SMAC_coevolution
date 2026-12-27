"""V9 planning inference. Only structured, tool-free outputs from the requested model."""
from pathlib import Path
import time
import json
from jsonschema import Draft202012Validator
from .stage1 import (DIR, MODEL, digest, save_json, read, require, llm_driver,
                     skill_task_v9_schema, validate_skill_task_v9, tactical_program_v9_schema)
from .skill_tasks_v9 import diagnose_tactical_program_v9
from .scheduler_v9 import sanitize_program_v9

def wire(s):
    # The CLI supports a subset of JSON Schema. Check uniqueness locally after generation.
    if isinstance(s,list):
        return [wire(x) for x in s]
    if isinstance(s,dict):
        return {k:wire(v) for k,v in s.items() if k not in ("uniqueItems",)}
    return s

def query(name,prompt,schema,validate=None,folder=None):
    folder=(folder or DIR/"calls")/name
    acc=folder/"accepted.json"
    signed=digest([MODEL,"high",prompt,schema])
    def check(ans):
        Draft202012Validator(schema).validate(ans)
        if validate:
            validate(ans)
    if acc.exists():
        item=read(acc)
        require(item["input"]==signed,"prompt drift: "+name)
        check(item["answer"])
        return item["answer"]
    folder.mkdir(parents=True,exist_ok=True)
    suffix=""
    for _ in range(6):
        out=folder/f"attempt_{len(list(folder.glob('attempt_*'))):02d}"
        try:
            ans=llm_driver.request(prompt+suffix,wire(schema),out,provider="codex",model=MODEL,timeout=900)
            meta=read(out/"result.json")
            require(meta["model_requested"]==MODEL and meta["effort"]=="high" and
                    meta["model_reported"] in (None,MODEL) and meta["status"]=="complete","provider audit failed")
            check(ans)
            save_json(acc,dict(input=signed,model_requested=MODEL,effort="high",answer=ans,attempt=out.name,
                               usage=meta["usage"],model_reported=meta["model_reported"]))
            print("[GPT high]",name,meta["usage"],flush=True)
            return ans
        except Exception as exc:
            error=str(exc)[:650]
            save_json(out/"rejection.json",dict(error=error))
            print("[GPT rejected]",name,error[:220],flush=True)
            suffix="\nFix invalid previous output: "+error
            time.sleep(8)
    raise RuntimeError("No validated inference for "+name+"; no fallback")

CONTEXT="""You plan cooperative SMACv2 Protoss combat with a skill-only policy. JSON only. No tools.
Only development evidence is provided. A common loss concerns the tested programs only. Do not infer unseen enemies.
The opening cell is observed once; a group is chosen again each step, in order without overlap.
Regular rules use first match, dwell ends upon ineligibility or urgent events. Targeted overlays preserve
unassigned teammates' current tasks. Keep roles, targets and phases consistent. Health in [0,1].
Evidence distinguishes net deployment change, same-role parent substitution and invocation frequency.
Health of an ally is mean(hp fraction, shield fraction). low_enemy means a visible enemy
whose hp fraction plus shield fraction is at most 0.40. Attack availability is not weapon cooldown.
First_contact covers contact and 14 subsequent steps, unless 3 or fewer allies remain (endgame).
Spread opening means maximum pair distance over 5. Live spread is the maximum radius about centroid.
Melee cell means >=3 zealots. Support targeting *_to_pressured uses closest_threat, *_to_isolated
uses isolated_ally, other partners copy the primary goal. A skill's name is not proof of ability.
Use only ids in the output schema. Historical and locally rejected skills may be unavailable.
Prefer a robust broadly supported improvement. Treat small cells and one-off saves as uncertain.
"""

def evidence(program,active,others,cards,meta):
    return dict(current_program=program,diagnosis=diagnose_tactical_program_v9("active",active,others),
                skill_library=meta,paired_evidence=cards)

def demand(label,context,skills,active):
    schema=skill_task_v9_schema(skills)
    prompt=CONTEXT+"""Identify a missing capability in this active plan, using the failures and the measured
limits of the skills already available. Propose ONE trainable multiagent skill contract. Name the
failure and its cell evidence in need, expected revised deployment and a falsifiable stop condition
in expected_tactical_change. Do not duplicate an earlier contract. Use a short unique snake_case skill_name.
Select justifiable parent, primary group, support, target, phase, cell list without duplicates and reward weights.
Subgoal shaping uses geometry for the selected archetype, damage/confirmed kills, survival, tempo plus native team reward.
A skill stops as soon as its trigger, phase or target is no longer valid, or at episode termination.
Choose frequent, feasible triggers. Avoid too many conjuncts. 'pressured' and 'isolated' groups need the corresponding
require flags. No enemy or pressure requirements before contact. 'remaining_allies' as target requires partner none.
Use different primary and partner groups. Prefer eligible groups over rare unit types.
Each partner must have genuine opportunities. Use broad triggers with at least 8 of 150 episodes,
and at least 3 with both groups, on a replay of one in three development states.
Choose a non-self goal for isolated_ally. For rescue require an isolated ally. Focus/pursuit need
attack and visible damage. Regroup should reduce diameter without deaths. Screen must get close
and attack. Kiting requires move then attack. Peel must preserve HP while moving.
Inputs labeled precommit have no outcomes on the earlier requests. Choose complementary requests
from initial evidence only. Otherwise explain how any latest adoption or rejection changed this request.
"""
    def check(ans):
        from .measure import feasible
        validate_skill_task_v9(ans,skills)
        require(ans["target_group"]!="isolated_ally" or ans["goal_mode"]!="isolated_ally","self goal")
        require(ans["behavior_archetype"]!="isolated_ally_rescue" or ans["trigger_hints"]["require_isolated_ally"],
                "rescue needs isolation")
        require(feasible(ans,active),"rare or incompatible groups and trigger, broaden to a frequent opportunity")
        for m in context['skill_library'].values():
            old=m.get('task')
            if old and (old['skill_name']==ans['skill_name'] or all(old[k]==ans[k] for k in
                ['behavior_archetype','target_group','partner_group','active_phase','target_cells','trigger_hints'])):
                raise ValueError("Repeated skill or same intervention")
    return query("demand_"+label,prompt+json.dumps(context,sort_keys=True),schema,check)

def replan(label,context,skills,guided=False):
    if not guided:
        # Same count of upper-level decisions as Full, without influencing any training.
        schema={"type":"object","properties":{k:{"type":"string","minLength":8} for k in
                ["failure","role_reassignment","trigger_and_exit","risk"]},
                "required":["failure","role_reassignment","trigger_and_exit","risk"],"additionalProperties":False}
        brief=query("analysis_"+label,CONTEXT+"Analyze tactical deployment only. You cannot request training.\n"+
                    json.dumps(context,sort_keys=True),schema)
        context=dict(context,analysis=brief)
    schema=tactical_program_v9_schema(list(skills))
    schema['properties']['candidate_programs']['minItems']=3
    prompt=CONTEXT+"""Replan using this exact library. Output exactly 3 distinct concise full programs.
(1) local change to role/target and timing, (2) concurrent cooperating groups with selective reuse of supported new skills,
(3) a materially different alternative; avoid broad use of harmful skills. Differentiate contexts. You can retain or drop any admitted skill. Explain the
opportunity cost of changing helpers and reference a specific measured effect. Preserve valuable older
roles. Use meaningful ranges (1..6 live allies, spread 0..40 unless a restriction is intentional).
The final fallback skill applies to all unassigned allies. Do not demand an enemy during pre_contact. Keep 3-6 rules where possible.
When rewriting an overlay, include the intended remaining allies explicitly. A final broad rule shadows all later rules.
Remaining allies must be last in any group list. Opening cell lists must have unique elements. Use unique rule ids within a plan.
Do not output overlay keys. Summarize which paired results justified your changes in diagnosis_summary.
"""
    def check(ans):
        hashes=set()
        for p in ans['candidate_programs']:
            rules=p["tactical_rules"]
            require(len(set(r["rule_id"] for r in rules))==len(rules),"duplicate rule ids")
            for r in rules:
                w=r['when']
                require(w['min_alive_allies']<=w['max_alive_allies'] and w['min_live_spread']<=w['max_live_spread'],
                        "invalid bounds")
                require(w['phase']!='pre_contact' or not (w['require_low_hp_enemy'] or w['require_pressured_ranged']),
                        "pre-contact enemy condition")
                require("remaining_allies" not in [a['group'] for a in r['assignments'][:-1]],"remaining_allies must be last")
            hashes.add(digest([p["min_dwell_steps"],p["default_fallback"],[(r['when'],r['assignments']) for r in rules]]))
        require(len(hashes)==3,"duplicate deployments")
    ans=query("replan_"+label,prompt+json.dumps(context,sort_keys=True),schema,check)
    return [sanitize_program_v9(p) for p in ans["candidate_programs"]]
