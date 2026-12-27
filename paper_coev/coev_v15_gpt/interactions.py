"""Opening-paired tests for already sealed head-group and card controls."""
import numpy as np
from .report import BLIND_PANELS,OUT,SEEDS,SYN,read,save_json,assert_paired,seed_dir,uncertainty
from .live import REPORT

def main():
    doc=read(OUT/"paired_report.json")
    all_panels={}
    lines=["# 首轮技能与后续技能组的条件互补","",
           "在最终检查点、同一套最终战术下，分别将首轮技能和后续技能组的动作头替换为固定的基座默认头。交互差为两组都保留的胜场，减去两种单独保留的胜场，再加回两组都替换的胜场。逐局计算后按开局和种子重采样，以下属于次要证据。",""]
    for panel,title in zip(BLIND_PANELS[:2],["自然分布","困难分散"]):
        data=[];diff_cards=[];res={}
        lines.extend(["## "+title,"","|种子|总局数|后续组关闭时首轮贡献|后续组开启时首轮贡献|交互净局|两组同局使用|","|---|---:|---:|---:|---:|---:|"])
        for s in SEEDS:
            d=seed_dir(s)
            src=read(d/"test_lock.json")["src_map"]
            records=[read(d/"blind"/panel/(src[k]+".json")) for k in SYN+["bicoskill_true_cards","bicoskill_shuffled_cards"]]
            for r in records:assert_paired(records[0],r)
            y=np.array([[int(e["won"]) for e in r["episodes"]] for r in records])
            z=y[3]-y[2]-y[1]+y[0]
            co=doc["panels"][panel]["by_seed"][str(s)]["interaction"]["co_use_n"]
            w0=int((y[1]-y[0]).sum());w1=int((y[3]-y[2]).sum())
            data.append(z);diff_cards.append(y[4]-y[5])
            res[s]=dict(first_alone=w0,first_conditional=w1,interaction=int(z.sum()),n=len(z),co_use=co,by_opening=uncertainty([z]))
            lines.append(f"|{s}|{len(z)}|{w0:+d}|{w1:+d}|{int(z.sum()):+d}|{co}|")
        t=uncertainty(data)
        c=uncertainty(diff_cards)
        all_panels[panel]=dict(by_seed=res,interaction=t,cards=c)
        lines.extend(["",f"交互差为 {t['mean_pp']:+.2f} 个百分点，95% 重采样区间 {t['seed_and_case_ci95']}。真能力卡相对错配卡的一次性重规划差为 {c['mean_pp']:+.2f} 个百分点，区间 {c['seed_and_case_ci95']}。",""])
    lines+=["## 这组结果能说明什么","",
            "8200 的自然分布中，后续技能出现后，首轮技能的边际贡献从 8 局变为 16 局。但在困难分散面板上，交互从正变负。8300 的后续两项没有实际部署，不能从该种子的零交互断言两项技能都没有潜力。","",
            "这里测量的是首轮技能与后两项整体的条件互补。[另一项诊断](PAIRS.md)测量第二轮暂存技能与第三轮掩护技能，战术、参照头及数据面板均不同。两个问题需要分别回答。","",
            "[逐种子数据](../../runs/bicoskill_v15_gpt/interaction_readout.json) · [完整主表](../../runs/bicoskill_v15_gpt/REPORT.md)"]
    save_json(OUT/"interaction_readout.json",all_panels)
    (REPORT/"INTERACTIONS.md").write_text("\n".join(lines)+"\n")

if __name__=="__main__":main()
