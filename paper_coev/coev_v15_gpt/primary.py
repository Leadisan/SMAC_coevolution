"""Report the single registered primary endpoint after all six files are present."""
from .supervise import SEEDS,OUT,seed_dir,read,sha,inputs,assert_paired,save_json,require,now,load_panel_v15
from .report import FULL,DEC,contrast,uncertainty
from .live import REPORT

def main():
    inputs()
    panel="blind_in_dist_300"
    expected=load_panel_v15(panel)
    seal=read(OUT/"sealed.json")
    require(sha(OUT/"design.json")==seal["design_sha"] and sha(OUT/"protocol.json")==seal["protocol_sha"],"design drift")
    jobs=[]
    for s in SEEDS:
        d=seed_dir(s)
        lock=read(d/"test_lock.json")
        h=sha(d/"test_lock.json")
        require(h==seal["lock_sha"][str(s)],"lock drift")
        pair=[]
        for k in [FULL,DEC]:
            path=d/"blind"/panel/(lock["src_map"][k]+".json")
            ck=lock["plans"][k]["policy_ckpt"]
            require(sha(ck)==seal["weights"][ck],"model drift")
            if not path.exists():
                print("waiting for all three paired outputs")
                return
            pair.append(path)
        jobs.append((s,h,pair))
    r={}
    deltas=[]
    ref=None
    for s,h,pair in jobs:
        a,b=[read(p) for p in pair]
        if ref is not None:assert_paired(ref,a)
        ref=a
        for x in [a,b]:
            require(x["panel_sha256"]==expected["sha256"] and x["lock_sha256"]==h, "wrong trial")
            require(len(x["episodes"])==x["n"]==300 and sum(int(e["won"]) for e in x["episodes"])==x["wins"], "summary")
            require([e["case_id"] for e in x["episodes"]]==[c["case_id"] for c in expected["cases"]], "case order")
            require(x["steps"]["test_eval"]==sum(e["ep_len"] for e in x["episodes"]),"native steps")
        r[s]=contrast(a,b)
        deltas.append([int(x["won"])-int(y["won"]) for x,y in zip(a["episodes"],b["episodes"])])
    u=uncertainty(deltas)
    totals={k:sum(x[k] for x in r.values()) for k in ("n","saved","broken","a","b")}
    totals["delta_pp"]=u["mean_pp"]
    save_json(OUT/"primary_readout.json",dict(time=now(),by_seed=r,pooled=totals,uncertainty=u))
    rows=["# BiCoSkill V15-G 预定主比较","",
          "逐轮双向减去基座时固定课程、训练后集中规划。三个训练种子各 300 个神族 5v5 开局，所有开局严格重启，逐局比对初始状态哈希与开局种子。","",
          "|训练种子|逐轮双向|预定课程|救回|损失|胜率差（百分点）|","|---|---:|---:|---:|---:|---:|"]
    for s,z in [*r.items(),("合计",totals)]:
        rows+=[f"|{s}|{z['a']}/{z['n']} ({z['a']/z['n']:.1%})|{z['b']}/{z['n']} ({z['b']/z['n']:.1%})|{z['saved']}|{z['broken']}|{z['delta_pp']:+.2f}|"]
    rows+=["",f"以配对差值为单位，分别重采样种子和开局 20,000 次，95% 区间为 {u['seed_and_case_ci95']} 个百分点。仅对开局重采样为 {u['fixed_seeds_case_ci95']}。只有三个训练种子，区间只供敏感性分析。",
           "","[预先登记的指标](../../runs/bicoskill_v15_gpt/protocol.json) · [封存方案](../../runs/bicoskill_v15_gpt/sealed.json) · [配对结果](../../runs/bicoskill_v15_gpt/primary_readout.json)"]
    (REPORT/"PRIMARY.md").write_text("\n".join(rows)+"\n")
    print(totals,u)

if __name__=="__main__":main()
