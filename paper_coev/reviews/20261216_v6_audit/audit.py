"""Read-only checks of V6 inputs. Writes only next to this script. No SC2 or model API."""
import json
import sys
from pathlib import Path
from collections import Counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
import numpy as np
from paper_coev.coev_v6 import coev_loop as v
from paper_coev.coev_v5.ledger_env import read_journal
from paper_coev.coev_v52b.stats import compare, holm
from paper_coev.protocol import assert_paired, digest, save_json

P, read, sha, check = v.DIR, v.read, v.sha, v.require
BASE, FULL, U, GEN, STATIC = "backbone_base","bicoskill_v6_full","unconstrained_functional","gen_eq_budget","static_functional"


def journals(name):
    files=sorted((P/name).glob("worker_*.steps"))
    check(len(files)>0,"no journals "+name)
    total=sum((read_journal(f) for f in files),Counter())
    if (P/name/"steps.json").is_file():
        check(total==Counter(read(P/name/"steps.json")), "receipt count "+name)
    return total


def episodes(path, panel, ref=None):
    x=read(path)
    assert_paired(x,ref or x)
    check(x["panel_sha256"]==panel["sha256"] and x["n"]==len(panel["cases"])==len(x["episodes"]),str(path))
    check(x["outcomes"]==[int(e["won"]) for e in x["episodes"]] and sum(x["outcomes"])==x["wins"],"wins")
    for e,c in zip(x["episodes"],panel["cases"],strict=True):
        check(e["case_id"]==c["case_id"] and e["seed"]==c["seed"],"case order")
        check(v.opening_cell_from_label(e["opening_regime"])==e["planner_telemetry"]["opening_cell"],"observed cell")
    if "steps" in x:
        check(sum(x["steps"].values())==sum(e["ep_len"] for e in x["episodes"]),"native step count")
    return x


def telemetry(d,ref):
    r=Counter()
    exits=Counter()
    subgroups={}
    for e,b in zip(d["episodes"],ref["episodes"],strict=True):
        t=e["planner_telemetry"]
        check(t["actions_sha256"] and b["planner_telemetry"]["actions_sha256"],"action hash absent")
        changed=t["actions_sha256"]!=b["planner_telemetry"]["actions_sha256"]
        r["action_changes"]+=int(changed)
        if not t["skill_events"]:
            r["different_without_recorded_event"]+=int(changed)
            continue
        r["triggers"]+=1
        check(len(t["skill_events"])==1,"unexpected stack")
        h=t["skill_events"][0]
        r["local_success"]+=int(h["local_success"])
        r["support_steps"]+=h["support_person_steps"]
        r["elapsed"]+=h["duration"]
        r["primary_person_steps"]+=h["primary_agent_steps"]
        r["entry_sum"]+=h["enter_step"]
        exits[h["exit_reason"]]+=1
        for key in [h["exit_reason"],"local_yes" if h["local_success"] else "local_no"]:
            z=subgroups.setdefault(key,Counter())
            z["n"]+=1
            z["saved"]+=int(e["won"] and not b["won"])
            z["lost"]+=int(b["won"] and not e["won"])
    return dict(**r,exits=exits,subgroups=subgroups)


def check_call(name,answer):
    path=P/"calls"/name
    acc=read(path/"accepted.json")
    att=path/acc["attempt"]
    prompt=(att/"prompt.txt").read_text()
    schema=read(att/"schema.json")
    meta=read(att/"result.json")
    check(meta["model_reported"]==v.MODEL==acc["model"] and meta["status"]=="complete",name)
    check(acc["input"]==digest([prompt,schema,v.MODEL]),"call digest")
    check(read(att/"response.json")==acc["answer"]==answer,"call answer")
    v.Draft202012Validator(schema).validate(answer)
    return json.loads(prompt.splitlines()[-1])


def main():
    proto=v.verify_v6()
    history=v.Exclusions.historical(P)
    check(history.files==proto["history"],"historical panel hash")
    panels={}
    for label in proto["panels"]:
        panel=read(P/"panels"/(label+".json"))
        for c in panel["cases"]:
            history.add(c)
        panels[label]=panel
    lock=read(P/"test_lock.json")
    check(lock["panels"]==proto["panels"] and lock["backbone_sha"]==sha(v.BACKBONE_CKPT)==proto["backbone_sha"],"backbone")
    plans=lock["plans"]
    check(plans[BASE]==plans[FULL]==plans[U] and not plans[FULL]["entries"],"identical plans")
    check(sha(Path(lock["gen_eq_ckpt"]))==lock["gen_eq_sha"]==read(P/"gen_eq_budget/receipt.json")["final_sha"],"general checkpoint")
    check(read(P/"gen_eq_budget/train_log.json")["meta"]["init_ckpt"]==str(v.BACKBONE_CKPT),"general parent")
    gen=journals("native_train_gen_eq_budget")
    check(gen==Counter(read(P/"gen_eq_budget/receipt.json")["ledger"]),"general ledger")
    out=dict(n_historical_panels=len(history.files),panel_sha=proto["panels"],test_lock=sha(P/"test_lock.json"),
             training={"general":gen},calibration={},blind={},feedback=[],models={},adopted={})
    exp=episodes(P/"dev/explore_backbone_base.json",panels["dev_explore_120"])
    cal=episodes(P/"dev/calib_backbone_base.json",panels["dev_calib_150"])
    check(journals("native_dev_backbone_base")==Counter(cal["steps"])+Counter(exp["steps"]),"dev ledger")
    out["explore"]=v.summarize_failure_diagnostics(exp)
    out["calibration_baseline"]={"wins":cal["wins"],"n":cal["n"]}
    target=[e for e in cal["episodes"] if e["planner_telemetry"]["opening_cell"]=="spread_balanced"]
    out["calibration_baseline"]["spread_balanced"]=[sum(int(e["won"]) for e in target),len(target)]
    out["shared_measurement"]=journals("native_dev_backbone_base")["dev_eval"]
    out["candidate_measurement"]={}
    probes=[]
    for arm,method in (("adaptive",FULL),("static",STATIC)):
        state=read(P/f"state_{arm}.json")
        check(plans[method]["entries"]==state["final_plan"],"frozen deployment")
        check(plans[method]["backbone"]==str(v.BACKBONE_CKPT),"wrong parent")
        out["adopted"][arm]=[row["contract"]["skill_name"] for row in state["final_plan"]]
        total=Counter()
        out["candidate_measurement"][arm]=0
        for h in state["rounds"]:
            r=h["round"]
            key=f"{arm}_r{r}"
            c=h["contract"]
            v.validate_contract_semantics(c)
            check(c==read(P/f"decisions/{arm}_contract_r{r}.json"),key+" contract")
            if arm=="adaptive":
                args=check_call(f"v6_contract_r{r}",c)
                check(args["explore_diagnostics"]==out["explore"],"changed exploration")
                out["feedback"].append(dict(r=r,explore_digest=digest(args["explore_diagnostics"]),
                                            prior=args["prior_rounds"]))
            rec=h["train_rec"]
            check(rec["contract"]==c and rec["backbone_sha"]==lock["backbone_sha"],"training input")
            check(rec==read(Path(rec["primary_ckpt"]).parents[1]/"receipt.json"),"training receipt")
            budget=Counter()
            for role in ("primary","support"):
                if not rec[role+"_ckpt"]:
                    continue
                ck=Path(rec[role+"_ckpt"])
                log=read(ck.parent/"train_log.json")
                check(log["init_sha"]==lock["backbone_sha"] and sha(ck)==rec[role+"_sha"]==log["final_sha"],"weights")
                j=journals(f"native_train_{key}_{role}")
                check(j==Counter(rec["ledger_"+role]),key+" ledger")
                a=rec["audit_"+role]
                check(a==log["audit"] and j==Counter(pre_option=a["pre_trigger_steps"],
                      skill_train=a["active_skill_steps"],combat=a["post_handover_steps"]),"skill phases")
                budget+=j
                out["models"][key+"_"+role]=dict(**a,active_samples=log["active_samples_total"],
                    updates=log["history"][-1]["update"],last_kl=log["history"][-1]["kl"],seed=log["seed"])
            check(sum(budget.values())==rec["total_native_steps"],key+" steps")
            total+=budget
            out["training"][key]=budget
            cand={}
            for f in sorted((P/"dev"/(key+"_calib")).glob("*.json")):
                cand[f.stem]=episodes(f,panels["dev_calib_150"],cal)
            check(journals("native_calib_"+key)==sum((Counter(d["steps"]) for d in cand.values()),Counter()),"calibration ledger")
            out["candidate_measurement"][arm]+=sum(d["steps"]["dev_eval"] for d in cand.values())
            if arm=="adaptive":
                probes.append(cand["scoped_target" if r<3 else "scoped_support_nearest_melee"])
            card,expand=v.summarize_calibration_card(cal,cand,c)
            check(card==read(P/f"decisions/{arm}_calib_card_r{r}.json"),"feedback diff")
            decision=read(P/f"decisions/{arm}_adopt_r{r}.json")
            sent=check_call(f"v6_adopt_{key}",decision)
            check(sent["calib_card"]==card and decision==h["adoption"],"adoption")
            info={}
            for name,d in cand.items():
                tele=telemetry(d,cal)
                check(tele["different_without_recorded_event"]==0,"mismatch outside trigger")
                if name.startswith("scoped"):
                    check(not any(e["planner_telemetry"]["skill_events"] and not v.opening_matches_scope(
                        dict(cell=e["planner_telemetry"]["opening_cell"],**e["opening_regime"],
                             has_rare=e["planner_telemetry"]["opening_has_rare"]),c["target_scope"]) for e in d["episodes"]),"outside scope")
                info[name]=tele
            support={k:compare(x["outcomes"],cand["scoped_support_none"]["outcomes"]) for k,x in cand.items()
                     if k.startswith("scoped_support_") and k!="scoped_support_none"}
            out["calibration"][key]=dict(card=card,telemetry=info,decision=decision,support_vs_none=support)
            check(not h["adopted"] or r==3,"incumbent changed before last calibration")
        out["training"][arm]=total
        check(sum(total.values())==state["total_native_train_steps"],"training total")
    responses=Counter()
    for i,e in enumerate(cal["episodes"]):
        if e["planner_telemetry"]["opening_cell"]=="spread_balanced":
            key=[int(x["outcomes"][i]) for x in [cal,*probes]]
            responses["".join(map(str,key))]+=1
    out["adaptive_scope_overlap"]=dict(order=["backbone","opening","phase","parallel_nearest_melee"],
        patterns=responses,previous_losses_rescued_by_any=sum(n for k,n in responses.items() if k[0]=="0" and "1" in k[1:]),
        previous_wins_lost_by_any=sum(n for k,n in responses.items() if k[0]=="1" and "0" in k[1:]))
    for entry in plans[STATIC]["entries"]:
        check(entry["contract"]==read(P/"decisions/static_contract_r3.json") and entry["chosen_support_mode"]=="none","plan")
        receipts=read(P/"state_static.json")["rounds"][2]["train_rec"]
        for role in ("primary","support"):
            check(entry[role+"_ckpt"]==receipts[role+"_ckpt"],"deployed path")
    total5=Counter()
    for k,panel in panels.items():
        if k.startswith("dev"):
            continue
        folder=P/"blind"/k
        base=episodes(folder/(BASE+".json"),panel)
        data={}
        for name in plans:
            d=episodes(folder/(name+".json"),panel,base)
            check(d["lock_sha256"]==out["test_lock"],"deployment lock")
            if k!="blind_6v6_150":
                total5+=Counter(d["steps"])
                check(d["backbone_sha256"]==sha(Path(plans[name]["backbone"])),"backbone loaded")
            t=telemetry(d,base)
            if name in (FULL,U,BASE):
                check(t["action_changes"]==0 and d["outcomes"]==base["outcomes"] and not t.get("triggers"),"duplicate policy mismatch")
            if name==STATIC:
                check(t["support_steps"]==0,"unexpected support")
            data[name]=dict(wins=d["wins"],n=d["n"],telemetry=t,full_vs=compare(base["outcomes"],d["outcomes"]))
        out["blind"][k]=data
    check(journals("native_blind_5v5_00")==total5,"blind native")
    out["blind_native_5v5"]=total5
    primary={k:d["full_vs"] for k,d in out["blind"]["blind_300"].items() if k!=FULL}
    adj=holm({k:x["p"] for k,x in primary.items()})
    saved=read(P/"v6_results.json")["tests"]
    for k,x in primary.items():
        check(saved[FULL+"_vs_"+k]==dict(**x,holm_4=adj[k]),"primary test mismatch")
    out["holm"]=adj
    o=read(v.RUNS/"bicoskill_v53_1m_s1530/test_lock.json")
    out["different_from_v53"]={k:o["panels"][k]!=proto["panels"][k] for k in o["panels"] if k in proto["panels"]}
    official=v.RUNS/"bicoskill_v53_1m_s1530/official_baselines"
    out["external_baselines"]={}
    for key in ("qmix_1m","mappo_1m","dmawm_405k"):
        x=read(official/"evals"/f"blind_300__official_{key}.json")
        check(x["panel_sha256"]==o["panels"]["blind_300"]!=proto["panels"]["blind_300"],"external panel")
        check(x["wins"]==sum(x["outcomes"])==sum(int(e["won"]) for e in x["episodes"]),"external wins")
        assert_paired(read(official.parent/"blind/blind_300/guided_r7_route.json"),x)
        ended=read(official/f"train_{key}_s101/training_exit.json")
        check(ended["status"]=="training_loop_returned","incomplete")
        out["external_baselines"][key]=dict(wins=x["wins"],orig_panel=x["panel_sha256"],
                checkpoint=x["checkpoint"],real_steps=ended.get("real_env_steps") or int(Path(x["checkpoint"]).name),
                imagined=ended.get("imagination_steps_total"))
    save_json(HERE/"audit.json",out)
    print("Passed",out["test_lock"],out["training"],out["calibration_baseline"])
    for name,s in out["blind"].items():
        print(name,[z["wins"] for z in s.values()],s[STATIC]["telemetry"].get("triggers"),s[GEN]["full_vs"]["p"])


if __name__=="__main__":
    main()
