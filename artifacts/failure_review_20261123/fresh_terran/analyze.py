"""Audit native Terran loss paths. Enemy replay orders are for retrospective checks only."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import gzip
import json
import math
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/"artifacts/dual_track_20261122/terran"))
from features import in_range, proposed_relay

NAMES={48:"陆战队员",51:"掠夺者",54:"医疗机"}
MOVE={0:"无动作",1:"停",2:"北",3:"南",4:"东",5:"西"}
LABEL={"win":"胜","loss":"负","draw":"平","timeout":"平"}
def read(p):
    with (gzip.open(p,"rt") if p.suffix==".gz" else p.open()) as f:
        return json.load(f)

def death(side,truth):
    for i,(a,b) in enumerate(zip(truth,truth[1:])):
        units=[k for k,u in a[side].items() if u[0]!=54 and u[1]>0 and b[side][k][1]<=0]
        if units:
            return i+1, sorted(units)
    return None,[]

def command(i, f):
    a=f["actions"][i]
    if a<6:return MOVE[a]
    return ("治u" if f["allies"]["u"+str(i)][0]==54 else "打e")+str(a-6)

def guns(f):
    return {k:u for k,u in f["allies"].items() if u[0]!=54}

def aim(f,victim,order):
    allies=guns(f); victim="u"+victim; v=allies[victim]
    threats=[e for e,w in f["enemies"].items() if w[0]!=54 and in_range(w,v)]
    # Require reachability under native weapon geometry AND permissibility of the SMAC action.
    ready=[a for a,w in allies.items() if a!=victim and w[3]<=8 and any(in_range(w,f["enemies"][e]) and f["masks"][int(a[1:])][6+int(e[1:])] for e in threats)]
    # Offline opponent orders, intersected with actual distance, including enemies outside allied observations if present below.
    targeting=[e for e,t in order["targets"].items() if t==victim]
    confirmed=[e for e in threats if e in targeting]
    return dict(threats=threats,ready=ready,explicit=targeting,focus=confirmed)

def audit(base,other):
    r=read(base/"result.json"); o=read(other/"result.json")
    tr=read(base/"trace.json.gz"); ct=read(other/"trace.json.gz"); obs=read(base/"observed_after.json.gz"); opos=read(other/"observed_after.json.gz")
    orders=read(base/"enemy_orders.json.gz")
    assert len(tr)==len(orders)==len(obs)-1 and len(ct)==len(opos)-1
    assert r["errors"]==o["errors"]==0 and all(r[k]==o[k] for k in ("seed","scenario","initial","version")) and obs[0]==opos[0]
    for f,of in zip(tr,ct):
        assert f["step"]==of["step"] and f["allies"]==of["allies"] and f["enemies"]==of["enemies"] and f["masks"]==of["masks"]
        if f["actions"]!=of["actions"]:break
    first=next((i+1 for i,(f,c) in enumerate(zip(tr,ct)) if f["actions"]!=c["actions"]),None)
    assert all(a==b for a,b in zip(obs[:first],opos[:first])) if first else obs==opos
    assert first is not None or (len(tr)==len(ct) and r["outcome"]==o["outcome"])
    own,vs=death(1,obs); foe,es=death(2,obs)
    spread=max(math.dist(a[2:],b[2:]) for a,b in combinations(obs[0][1].values(),2))
    mids=any(u[0]==54 for u in obs[0][1].values())
    relay={g:next((j+1 for j,(prev,f) in enumerate(zip([None]+tr,tr)) if proposed_relay(f,f["actions"],prev,g)),None) for g in (False,True)}
    # Tree offers are measured on the actual combined deployment trajectory.
    offer=next((f["step"] for f in ct if "tree_accept_" in f["mode"] or "tree_keep_" in f["mode"]),None)
    accept=next((f["step"] for f in ct if "tree_accept_" in f["mode"]),None)
    a=dict(stage=base.parents[1].name,game=int(base.name),seed=r["seed"],result=r["outcome"],candidate=o["outcome"],steps=len(tr),
           after_own=own,victims=["u"+k for k in vs],after_foe=foe,foes=["e"+k for k in es],
           order=("own" if own and (foe is None or own<foe) else "enemy" if foe and (own is None or foe<own) else "same" if own else "none"),
           split=spread>6,med=mids,wide=relay[False],strict=relay[True],tree_offer=offer,tree_accept=accept,
           changed=first,changed_by_own=(first<=own) if first and own else None)
    a["held_lead"] = any(
        sum(u[0]!=54 and u[1]>0 for u in fr[1].values()) >
        sum(u[0]!=54 and u[1]>0 for u in fr[2].values()) for fr in obs[:-1])
    previous = set()
    warning = None
    for f in tr[:min(v for v in (own,foe,len(tr)) if v is not None)]:
        armed = guns(f)
        candidates = set()
        for ally in armed:
            exposed = aim(f,ally[1:],{"targets":{}})
            if len(exposed["threats"])>=2 and not exposed["ready"]:
                candidates.add(ally)
        if candidates & previous:
            warning = [f["step"],sorted(candidates & previous)]
            break
        previous = candidates
    a["public_warning"] = warning
    if own:
        window=[]
        for j in range(max(0,own-3),own):
            for v in vs:
                assert "u"+v in tr[j]["allies"]
            c=[aim(tr[j],v,orders[j]) for v in vs]
            window.append(c)
        a["exposed"]=any(len(x["threats"])>=2 and not x["ready"] for x in window[-1])
        a["explicit_focus"]=any(len(x["focus"])>=2 for x in window[-1])
        a["focus_no_cover"]=any(len(x["focus"])>=2 and not x["ready"] for x in window[-1])
        a["repeated"]=any(sum(len(c[vi]["threats"])>=2 and not c[vi]["ready"] for c in window)>=2 for vi in range(len(vs)))
        a["last_frame"]=window[-1]
    lines=[]
    if r['outcome']!='win' or r['outcome']!=o['outcome']:
        p=lambda dn,file: (dn/file).relative_to(HERE).as_posix()
        lines=[f"# 人族 {a['stage']}/{a['game']:03}　种子 {a['seed']}", "",
               f"原部署{LABEL[a['result']]}，组合候选{LABEL[a['candidate']]}。原部署共 {len(tr)} 拍。敌方命令来自赛后回放，受击后的血量取引擎帧。","",
               f"原部署[原生回放]({p(base,'episode.SC2Replay')}) · [逐拍可见状态与动作]({p(base,'trace.json.gz')}) · [赛后敌方命令]({p(base,'enemy_orders.json.gz')}) · [双方逐拍血量]({p(base,'observed_after.json.gz')})。组合候选[原生回放]({p(other,'episode.SC2Replay')}) · [逐拍指令]({p(other,'trace.json.gz')})。","",
               f"我方首次地面减员发生在第 {own} 拍之后，单位 {', '.join(a['victims']) or '无'}。敌方首次地面减员发生在第 {foe} 拍之后，单位 {', '.join(a['foes']) or '无'}。两部署首次发出不同命令的步号为 {first or '无'}。".replace('第 None 拍之后','本局未发生'),
               "", "表中为原部署。指令和敌方指向均取这拍开始时；血量变化是该拍执行后的净变化，包含治疗。医疗机的指令指向己方单位。","",
               "| 步 | 我方存活单位发出的命令 | 敌方有明确点敌命令的地面单位 | 我方血量变化 | 敌方血量变化 |","|---:|---|---|---|---|"]
        if first:
            f,c=tr[first-1],ct[first-1]
            switch="、".join(f"u{i} 从「{command(i,f)}」改为「{command(i,c)}」" for i in range(5) if f["actions"][i]!=c["actions"][i])
            lines[6]+=f" 第 {first} 拍{switch}；候选此后继续自己的整局部署。"
        def hp(j,side,prefix):
            b,c=obs[j][side],obs[j+1][side]
            return "、".join(f"{prefix}{k} {u[1]:g}→{c[k][1]:g}" for k,u in b.items() if u[1]!=c[k][1]) or "—"
        for j,f in enumerate(tr):
            cmds="、".join(f"{k}{command(int(k[1:]),f)}" for k in f["allies"])
            targets="、".join(f"{e}→{u}" for e,u in sorted(orders[j]["targets"].items())) or "—"
            lines.append(f"| {j+1} | {cmds} | {targets} | {hp(j,1,'u')} | {hp(j,2,'e')} |")
        lines.extend(["","单位配置："+"、".join("u"+i+" "+NAMES[u[0]] for i,u in obs[0][1].items())+"；敌方为"+"、".join("e"+i+" "+NAMES[u[0]] for i,u in obs[0][2].items())+"。"])
        # All per-game pages are placed in this directory to keep paths simple.
        page=f"{a['stage']}_{base.name}.md"
        (HERE/page).write_text("\n".join(lines)+"\n")
        a["page"]=page
    return a

def summary(rows):
    by={}
    for result in sorted({x["result"] for x in rows}):
        subset=[x for x in rows if x["result"]==result]
        keys=("med","split","changed","wide","strict","tree_offer","tree_accept","after_own","explicit_focus","focus_no_cover","exposed","repeated","public_warning","held_lead")
        by[result]=dict(n=len(subset),**{k:sum(bool(x.get(k)) for x in subset) for k in keys},
                        early=sum(x["changed_by_own"] is True for x in subset),order=dict(Counter(x["order"] for x in subset)))
    return dict(count=len(rows), results=by, paired=dict(Counter(x["result"]+">"+x["candidate"] for x in rows)),blocks={
        s:dict(Counter(x["result"]+">"+x["candidate"] for x in rows if x["stage"]==s)) for s in ("S1","S2","S3")},
        strata={k:dict(Counter(x["result"] for x in rows if (x["med"]==m and x["split"]==sp))) for m in (False,True) for sp in (False,True) for k in [f"med={m},spread>6={sp}"]})

def main():
    rows=[]
    for s in ("S1","S2","S3"):
        for n in range(1,201):
            stage=HERE/"games"/s
            rows.append(audit(stage/"join_line"/f"{n:03}",stage/"both_tracks"/f"{n:03}"))
    (HERE/"cases.json").write_text(json.dumps(rows,indent=2))
    (HERE/"summary.json").write_text(json.dumps(summary(rows),indent=2))
    losses=[x for x in rows if x["result"]!="win"]
    with (HERE/"新增人族败局索引.md").open("w") as f:
        f.write(f"# 新增人族原部署未胜局（{len(losses)} 局）\n\n三个种子组各自然抽取 200 个开局。各行的逐拍表含双方动作目标、血量变化及可下载的原生回放。u 为我方，e 为敌方，首损只计地面射手。\n\n| 组 / 局号 | 种子 | 原部署 / 候选 | 我方先损步、单位 | 敌方先损步、单位 | 首次改令步 |\n|---|---:|---|---|---|---:|\n")
        for x in losses:
            fmt=lambda time,units:f"{time}（{','.join(units)}）" if time else "无"
            f.write(f"| [{x['stage']}/{x['game']:03}]({x['page']}) | {x['seed']} | {LABEL[x['result']]} / {LABEL[x['candidate']]} | {fmt(x['after_own'],x['victims'])} | {fmt(x['after_foe'],x['foes'])} | {x['changed'] or '无'} |\n")
    print(json.dumps(summary(rows)))
if __name__=="__main__":main()
