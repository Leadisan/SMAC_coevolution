"""Final offline verification, including the independent, post-main R2 contrast."""
from collections import Counter
from pathlib import Path
import csv
import hashlib
import json
import re
from audit import HERE, RUN, RUNS, ROOT, check, assert_paired, compare, validate_panel
from postcheck import DIAG, DIR, OUT, ledger, panel_csv, read
from paper_coev.protocol import case_to_spec
from paper_coev.coev_v5.protocol_v5 import _identity, sha


def run():
    r2 = RUNS/"v52r_stage2_check_1530"
    first = HERE/"interrupted_1530"
    check(all((first/p).read_bytes()==(r2/p).read_bytes() for p in ["panels/r2.json","protocol.json"]),
          "different protocol on retry")
    check(not list(first.glob("fixed*.json")) and not list(first.glob("guided*.json")), "unexpected partial output")
    ledger(first/"native","test_eval",6360)
    check(sha(HERE/"round2_check.py")==read(r2/"protocol.json")["program"],"program drift")
    w = {k:read(r2/(k+".json")) for k in ("fixed","guided")}
    panels = [(d,f) for d in [RUN, DIAG, DIR, r2] for f in (d/"panels").glob("*.json")]
    seen, seeds = set(),set()
    for d,f in panels:
        doc = validate_panel(read(f))
        for c in doc["cases"]:
            cfg = _identity(case_to_spec(c))
            check(cfg not in seen and c["seed"] not in seeds,"duplicate")
            seen.add(cfg)
            seeds.add(c["seed"])
    check(len(seen)==1470,"panel count")
    p = read(r2/"panels/r2.json")
    check(p["sha256"]==read(r2/"protocol.json")["panel"],"panel drift")
    for k,d in w.items():
        check(d["panel_sha256"]==p["sha256"] and d["n"]==300==len(d["episodes"]),k)
        for e,c in zip(d["episodes"],p["cases"]):
            check(e["case_id"]==c["case_id"] and e["seed"]==c["seed"] and
                  e["planner_telemetry"]["regroup_version"]=="none", "case drift")
    panel_csv("same_round2.csv",w)
    r = read(r2/"results.json")
    check(r["all"]==compare(w["guided"]["outcomes"],w["fixed"]["outcomes"]), "round 2 test")
    steps = sum(e["ep_len"] for d in w.values() for e in d["episodes"])
    ledger(r2/"native","test_eval",steps)
    check(r["steps"]["test_eval"]==steps,"R2 receipts")
    summary = read(DIR/"results.json")
    check(not summary["inconsistent_same_model"],"test repetitions")
    for label,s in read(HERE/"postcheck.json")["legacy_panel_external_baselines"].items():
        published = read(RUN/"official_baselines/official_baselines_paired.json")
        row = next(x for x in published["rows"] if x["method"]==label.split("__")[1])
        check(row["wins"]==s["wins"] and row["mcnemar_p"]==s["F11_minus_baseline"]["p"],"baseline p")
    for pth,h in read(HERE/"sources.json").items():
        check(sha(ROOT/pth)==h,"legacy source drift "+pth)
    for pth in HERE.glob("*.md"):
        for link in re.findall(r'\]\(([^)]+)\)',pth.read_text()):
            check((HERE/link).exists(),"missing link "+link)
    output = dict(unique_cases=len(seen), failed_attempt_steps=6360, additional_completed_steps=steps,
                  new_successful_environment_steps=steps+read(HERE/"postcheck.json")["physical_new_steps"],
                  round2=r,main_interaction=summary["groups"]["all"]["interaction"])
    (HERE/"verification.json").write_text(json.dumps(output,sort_keys=True,indent=2)+"\n")
    files = []
    for root in [DIAG,DIR,OUT,r2]:
        files += sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in {".pt",".json",".steps"})
    files += sorted((RUN/"official_baselines").glob("blind*.json"))
    files += sorted(p for p in HERE.glob("*") if p.is_file() and p.name!="delivery.sha256")
    (HERE/"delivery.sha256").write_text("".join(f"{sha(p)}  {p.relative_to(ROOT)}\n" for p in files))
    print("verified",len(files),"files,",len(seen),"distinct cases, R2",r["all"])


if __name__=="__main__":
    run()
