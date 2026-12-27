"""Post-hoc R3 diagnostic. Frozen R2 fork; no model selection, blind file reads, or new LLM calls."""
from pathlib import Path
from unittest.mock import patch
import os,sys,subprocess,time
import torch
from paper_coev.coev_v15 import trainer_v15 as trainer
from .supervise import ROOT,OUT,seed_dir,read,sha,save_json,require,now,log,counts
from .run_v15 import load_panel_v15,DisjointPortLedgerEnv,eval_v15_program
from .report import contrast,uncertainty
from .live import REPORT

EXP=OUT.with_name("bicoskill_v15_gpt_reward_probe")
D=seed_dir(8200)
SEEDS=[8200812,8220812,8240812]
TAGS=["original","retreat"]


def lock():
    branch=read(OUT/"pair_probe_design.json")["design"]["pairs"]["8200"]
    task=read(D/"decisions/demand_s8200_bicoskill_r3.json")["task"]
    st=read(D/"arm_bicoskill/state.json")
    prev=Path(branch["prev_ckpt"])
    require(sha(prev)==branch["prev_hash"],"initial checkpoint drift")
    require(task["target_role"]=="primary" and task["target_goal_mode"]=="safe_retreat_vec"
            and task["behavior_archetype"]=="peel_and_cover_retreat","not the mismatched task")
    require(st["skill_to_slot"]==branch["slots"]["11"],"wrong skill map")
    cfg=dict(rollout_seeds=SEEDS,task=task,branch=branch,archetypes=st["archetype_by_skill"],
             source_sha=sha(__file__),trainer_sha=sha(trainer.__file__),
             endpoint="Post-hoc, 3 rollout seed pairs, one frozen 8200 upstream. 56000 phase A steps per branch. Compare retreat minus original, 120 paired dev_confirm openings. No model selection. No primary inference.",
             change="Change only the new pressured agent's auxiliary reward branch from cover to retreat. Actor still receives 'primary'. Partner and all other skills unchanged.",
             panel=load_panel_v15("dev_confirm_120")["sha256"])
    p=EXP/"design.json"
    if not p.exists():
        save_json(p,dict(created=now(),cfg=cfg))
    require(read(p)["cfg"]==cfg,"probe drift")
    return cfg


def job(i,mode):
    cfg=lock()
    seed=SEEDS[i]
    b=cfg["branch"]
    t=cfg["task"]
    name=TAGS[mode]
    dest=EXP/str(seed)/name
    ck=Path(b["prev_ckpt"])
    sid=b["skill_b"]
    slots=b["slots"]["11"]
    device=torch.device("cuda:"+str([3,0,1][i]))
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    hits=[0]
    class RewardRoute(trainer.RoleAwareSubgoalShapingV15):
        def compute_step_shaping(self,w,nxt_st,skill_ids,roles,archetype_by_skill):
            # A private copy for shaping only. The policy, assignment program and action goals are unchanged.
            shaping_roles=list(roles)
            for j,key in enumerate(skill_ids):
                if key==sid and roles[j]=="primary":
                    hits[0]+=int(nxt_st["alive"][j])
                    if mode:
                        shaping_roles[j]="peel"
            return super().compute_step_shaping(w,nxt_st,skill_ids,shaping_roles,archetype_by_skill)
    offset=40+10*(2*i+mode)
    vec=DisjointPortLedgerEnv(10,dest/"native",82004300+1000*i,port_slot_offset=offset)
    try:
        with patch.object(trainer,"RoleAwareSubgoalShapingV15",RewardRoute):
            tr=trainer.train_multi_skill_ppo_v15(vec,ck,b["program"],slots,[sid],cfg["archetypes"],dest/"train",
                       tag=f"probe_{seed}_{name}",freeze_trunk=True,warm_copy_from=(t["parent_skill_id"],sid),
                       target_cells=t["target_cells"],focused_frac=0.65,total_env_steps=56000,rollout_len=80,
                       actor_lr=2.2e-4,actor_lr_end=6e-5,critic_lr=4.5e-4,critic_lr_end=1.4e-4,
                       shaping_scale=0.06,warmup_critic_updates=1,seed=seed,device=device)
        require(hits[0]>0 and tr["max_frozen_drift"]==0.0,"missing exposure or drift")
        save_json(dest/"routing.json",dict(exposed_live_steps=hits[0],actor_role="primary",reward_route=name))
        ev=eval_v15_program(vec,load_panel_v15("dev_confirm_120"),b["program"],slots,Path(tr["final_ckpt"]),device=device)
        save_json(dest/"confirm.json",ev)
    finally:
        vec.close()
    led=counts(dest/"native")
    require(led["skill_train"]==56000 and led["dev_eval"]==sum(e["ep_len"] for e in ev["episodes"]),"bad steps")
    save_json(dest/"done.json",dict(exposed=hits[0],train_sha=sha(tr["final_ckpt"]),steps=led,wins=ev["wins"]))
    log("complete",seed,name,ev["wins"],hits[0])


def main():
    lock()
    workers=[]
    for i in range(3):
        for mode in (0,1):
            dest=EXP/str(SEEDS[i])/TAGS[mode]
            dest.mkdir(parents=True,exist_ok=True)
            with open(dest/"launch.log","x") as logf:
                workers.append(subprocess.Popen([sys.executable,"-Bu","-m","paper_coev.coev_v15_gpt.reward_probe",str(i),str(mode)],cwd=ROOT,stdout=logf,stderr=subprocess.STDOUT))
            time.sleep(3)
    codes=[p.wait() for p in workers]
    save_json(EXP/"exit.json",codes)
    require(not any(codes),"probe error")
    report()


def report():
    rows=["# 后撤任务与奖励分支错配的复训","",
          "主实验完成训练并封存后做的开发诊断，未改写任何主模型。使用同一个 8200 第二轮检查点，复用 GPT 第三轮任务及搭档、部署与观察，在三个新的或重放的随机数种子上分别训练两个 56,000 步专精版本。每对保留相同的采样种子和起始检查点，评估用 120 个相同确认集开局。","",
          "受压者的动作目标为 safe_retreat_vec，角色为 primary。原训练器仅对 peel 和 ranged_dps 触发后撤辅助奖励，因此这名受压队员实际走掩护分支。诊断版只为辅助奖励函数切换分支，策略输入中的角色仍为 primary。接应者沿用原分支，冻结参数不变。","",
          "|底层采样种子|原奖励胜场|对齐后胜场|救回|损失|原版有效步|对齐版有效步|",
          "|---|---:|---:|---:|---:|---:|---:|"]
    vals=[];data={}
    for s in SEEDS:
        o=EXP/str(s)
        b,a=[read(o/n/"confirm.json") for n in TAGS]
        z=contrast(a,b)
        data[s]=z
        hit=[read(o/n/"done.json")["exposed"] for n in TAGS]
        rows.append(f"|{s}|{z['b']}|{z['a']}|{z['saved']}|{z['broken']}|{hit[0]}|{hit[1]}|")
        vals.append([int(x["won"])-int(y["won"]) for x,y in zip(a["episodes"],b["episodes"])])
    u=uncertainty(vals)
    save_json(EXP/"result.json",dict(pairs=data,intervals=u))
    rows+=["",f"合计从 {sum(x['b'] for x in data.values())}/360 变为 {sum(x['a'] for x in data.values())}/360，差值 {u['mean_pp']:+.2f} 个百分点，重采样区间 {u['seed_and_case_ci95']}。有效步指新技能被分派且在下一帧仍存活、进入该奖励分支的智能体步。","",
           "仅检验一个上游检查点、一个角色映射在专精阶段的作用。该对照无法代表三个独立上游训练种子，也不能据此将整轮主比较差距全归因于奖励。","",
           "[实验方案](../../runs/bicoskill_v15_gpt_reward_probe/design.json) · [结果](../../runs/bicoskill_v15_gpt_reward_probe/result.json) · [原训练器](../../coev_v15/trainer_v15.py#L157) · [独立复训脚本](../../coev_v15_gpt/reward_probe.py)"]
    (REPORT/"REWARD.md").write_text("\n".join(rows)+"\n")
    log(data,u)


if __name__=="__main__":
    if len(sys.argv)==1:main()
    else:job(int(sys.argv[1]),int(sys.argv[2]))
