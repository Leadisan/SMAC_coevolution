"""Cross-check the new studies without forming new policies or launching workers."""
from collections import Counter
import csv
import json
from pathlib import Path
from audit import HERE, ROOT, assert_paired, check, compare, digest, validate_panel

from paper_coev.coev_v5.ledger_env import read_journal
from paper_coev.coev_v5.protocol_v5 import _identity, sha
from paper_coev.coev_v52b.common import V52, read
from paper_coev.coev_v52b.finish import locked
from paper_coev.coev_v52b.measure import key
from paper_coev.coev_v52b.repair import DIAG, OUT
from paper_coev.coev_v52b.study import DIR, MODEL, ROUNDS, controller
from paper_coev.protocol import case_to_spec


def ledger(folder, column, n):
    files = sorted(folder.glob("worker_*.steps"))
    check(len(files)>0, str(folder))
    counts = sum((read_journal(p) for p in files),Counter())
    check(counts==Counter({column:n}),f"{folder} {counts} expected {n}")
    return n


def panel_audit():
    seen, names, seeds = set(),{},set()
    for directory in (V52,DIAG,DIR):
        for f in sorted((directory/"panels").glob("*.json")):
            p = validate_panel(read(f))
            for c in p["cases"]:
                ident = _identity(case_to_spec(c))
                check(ident not in seen and c["seed"] not in seeds,str(f))
                seen.add(ident)
                seeds.add(c["seed"])
            names[p["suite"]] = p["sha256"]
    check(len(seen)==1170,"expected 650 legacy + 120 diagnostic + 400 matched")
    return dict(unique=len(seen),hashes=names)


def model_audit():
    calls = {}
    for p in sorted((DIR/"calls").glob("*/accepted.json")):
        rec = read(p)
        folder = p.parent/rec["attempt"]
        r = read(folder/"result.json")
        check(r["model_reported"]==MODEL and r["status"]=="complete",str(p))
        check(r["response_sha256"]==digest(rec["answer"])==digest(read(folder/"response.json")), "answer")
        check(sha(folder/"events.jsonl")==r["events_sha256"] and sha(folder/"prompt.txt")==r["prompt_sha256"],"events")
        check(r["schema_sha256"]==digest(read(folder/"schema.json")),"schema")
        calls[p.parent.name] = dict(attempt=rec["attempt"],model=r["model_reported"],
                                    prompt=r["prompt_sha256"],answer=r["response_sha256"],tokens=r["usage"]["total_tokens"])
    check(len(calls)==6,"wrong number of accepted LLM calls")
    return calls


def panel_csv(name, data):
    first = next(iter(data.values()))
    rows = []
    for k,d in data.items():
        assert_paired(first,d)
        check(d["outcomes"]==[e["won"] for e in d["episodes"]] and sum(d["outcomes"])==d["wins"],k)
    for i,e in enumerate(first["episodes"]):
        row = dict(case_id=e["case_id"],seed=e["seed"],initial_state=e["initial_state_hash"],cell=key(e))
        for k,d in data.items():
            ep = d["episodes"][i]
            check(key(ep)==row["cell"],"stratum drift")
            row[k] = int(ep["won"])
            t = ep["planner_telemetry"]
            row[k+"_policy"] = t.get("selected_sha256",t.get("regroup_version"))
            row[k+"_action"] = t["actions_sha256"]
        rows.append(row)
    with (HERE/name).open("w",newline="") as fp:
        w = csv.DictWriter(fp,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    freeze,p = locked()
    summary = read(DIR/"results.json")
    check(not summary["inconsistent_same_model"],"same model changes")
    for row in (HERE/"methods.sha256").read_text().splitlines():
        h, file = row.split()
        check(sha(HERE/file)==h,"source drift "+file)
    budget = {}
    for r,(n,s) in ROUNDS.items():
        cd = controller("guided",r).parent
        receipt = read(cd/"receipt.json")
        meta = read(cd/"train_log.json")["meta"]
        check(meta["seed"]==s and meta["env_steps_trained"]==n, "seed/budget")
        check(meta["contract_meta"]==receipt["choice"] and meta["init_ckpt"]==str(controller("guided",r-1)),
              "training choice or lineage")
        budget[f"guided_r{r}"] = ledger(DIR/f"native_train_r{r}","combat",n)
    dev = {f.stem:read(f) for f in sorted((DIR/"dev").glob("*.json"))}
    check(len(dev)==5,"dev coverage")
    panel_csv("matched_dev.csv",dev)
    budget["fixed_and_common_dev"] = ledger(DIR/"native_dev_fixed_123","dev_eval",
        sum(d["steps"]["dev_eval"] for k,d in dev.items() if not k.startswith("guided")))
    for r in [2,3]:
        budget[f"guided_dev_r{r}"] = ledger(DIR/f"native_dev_guided_{r}","dev_eval",dev[f"guided{r}"]["steps"]["dev_eval"])
    tests = {k:read(DIR/f"blind/{v}.json") for k,v in freeze["source"].items()}
    panel_csv("matched_test.csv",tests)
    for kind in ["fixed","guided"]:
        steps = sum(tests[k]["steps"]["test_eval"] for k in set(freeze["source"].values()) if k.startswith(kind+"_"))
        if steps:
            budget[kind+"_test"] = ledger(DIR/f"native_test_{kind}","test_eval",steps)
    check(read(DIAG/"diagnostic.json")["clean_control"],"diagnostic off-gate errors")
    diag = {f.stem:read(f) for f in sorted((DIAG/"evals").glob("*.json"))}
    check(len(diag)==9, "missing frozen interventions")
    budget["diagnostic"] = ledger(DIAG/"native","dev_eval",sum(v["steps"]["dev_eval"] for v in diag.values()))
    budget["repair_training"] = ledger(OUT/"native_train","skill_train",49152)
    diag["F11_bounded"] = read(OUT/"bounded_eval.json")
    budget["repair_evaluation"] = ledger(OUT/"native_eval","dev_eval",diag["F11_bounded"]["steps"]["dev_eval"])
    panel_csv("diagnostic_cases.csv",diag)
    check(not read(OUT/"comparison.json")["off_gate_mismatches"],"repair off-gate errors")
    official = {}
    for f in sorted((V52/"official_baselines").glob("blind300__*.json")):
        d = read(f)
        ref = read(V52/"blind_evals/blind300__F11.json")
        assert_paired(d,ref)
        check(d["panel_sha256"]==ref["panel_sha256"], "official mismatch")
        official[f.stem] = dict(wins=d["wins"],F11_minus_baseline=compare(ref["outcomes"],d["outcomes"]))
    out = dict(panels=panel_audit(),calls=model_audit(),native=budget,physical_new_steps=sum(budget.values()),
               physical_test_games=300*len(set(freeze["source"].values())),legacy_panel_external_baselines=official,
               test_lock=sha(DIR/"test_lock.json"))
    (HERE/"postcheck.json").write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
    print("verified",budget,out["physical_test_games"],"new test games")


if __name__=="__main__":
    main()
