"""One frozen, tool-free planner for all V15-G arms. Never substitute a provider."""
from pathlib import Path
import json
import time

from paper_coev.coev_v9.upper import MODEL, query
from paper_coev.coev_v14.upper import route, is_transport
from paper_coev.coev_v15.funnel_and_archive_v15 import (
    skill_task_v15_schema, validate_skill_task_and_coactivation_v15
)
from paper_coev.coev_v15.scheduler_v15 import tactical_program_v15_schema
from paper_coev.coev_v15.features_v15 import K0_NEURAL_SKILLS_V15

assert MODEL == "gpt-6.3-astra"


def ask(name, prompt, schema, sdir, check):
    base = sdir / "calls"
    folder = base / name
    if (folder / "accepted.json").exists():
        return query(name, prompt, schema, check, folder=base)
    if (sdir / "test_lock.json").exists() or (sdir.parent / "sealed.json").exists():
        raise ValueError("No planning after seal")
    while True:
        if not route():
            print("Waiting for local GPT route", name, flush=True)
            time.sleep(30)
            continue
        try:
            return query(name, prompt, schema, check, folder=base)
        except RuntimeError:
            rejected = sorted(folder.glob("attempt_*/rejection.json"), key=lambda p:p.stat().st_mtime)
            if not any(is_transport(p) for p in rejected[-6:]):
                raise
            print("GPT transport interrupted. Retrying the same request", name, flush=True)
            time.sleep(45)


def check_programs(answer):
    for p in answer["candidate_programs"]:
        ids = [r["rule_id"] for r in p["tactical_rules"]]
        if len(ids) != len(set(ids)):
            raise ValueError("Rule IDs must be unique per program.")
        for r in p["tactical_rules"]:
            if any(x["group"] == "remaining_allies" for x in r["assignments"][:-1]):
                raise ValueError("Assignments execute in order. remaining_allies must come last.")


def ask_llm_v15(name, prompt, schema, sdir):
    return ask(name, prompt, schema, sdir, check_programs)


def ask_llm_skill_task_v15(name, prompt, existing_skill_ids, explore_eval, incubated_rules, sdir,
                           current=None, reserved=()):
    def check(ans):
        if ans["target_group"] == "remaining_allies" and ans["partner_group"] != "none":
            raise ValueError("Targets are assigned first. remaining_allies leaves no units for a partner group.")
        stats=validate_skill_task_and_coactivation_v15(
            ans, existing_skill_ids, explore_eval=explore_eval, incubated_rules=incubated_rules)
        if current is None or explore_eval is None:
            return stats
        from paper_coev.coev_v15.funnel_and_archive_v15 import build_practice_program_v15
        from paper_coev.coev_v15.scheduler_v15 import rule_matches_step_digest_v15
        sid=ans["skill_name"]
        sid=sid if sid.startswith("sk_") else "sk_"+sid
        if sid in reserved:
            raise ValueError("A previous skill already uses this ID, choose a unique name.")
        trial,prog=build_practice_program_v15(current,ans,sid,incubated_rules=incubated_rules)
        live=0
        for ep in explore_eval["episodes"]:
            usage={r["rule_id"]:0 for r in prog["tactical_rules"]}
            ok=False
            for d in ep["planner_telemetry"]["public_step_digest"]:
                for r in prog["tactical_rules"]:
                    key=r["rule_id"]
                    if rule_matches_step_digest_v15(r["when"],d,usage[key]):
                        usage[key]+=1
                        ok=key==trial["rule_id"]
                        break
                if ok:
                    break
            live+=int(ok)
        stats["estimated_unblocked_episodes"]=live
        if live==0:
            raise ValueError("Earlier rules block all candidate trigger opportunities. Check insert_priority (0 acts first).")
        return stats
    schema = skill_task_v15_schema(existing_skill_ids)
    ans = ask(name, prompt, schema, sdir, check)
    return ans, check(ans)


if __name__ == "__main__":
    from paper_coev.config import ROOT
    d = ROOT / "paper_coev/runs/bicoskill_v15_gpt/synthetic_preflight"
    skills = list(K0_NEURAL_SKILLS_V15)
    prompt = "Synthetic schema compatibility check only. SMACv2 Protoss 5v5. JSON only. No tools. Provide a minimal valid example for this schema. Choose simple broad triggers. Skills: " + json.dumps(skills)
    print("route", route(), "model", MODEL, "effort high", flush=True)
    ask_llm_skill_task_v15("schema_task", prompt, skills, None, None, d)
    ask_llm_v15("schema_plan", prompt, tactical_program_v15_schema(skills), d)
