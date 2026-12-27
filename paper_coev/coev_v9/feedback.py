"""Development-only paired interventions and state-dependent skill evidence for V9."""
from copy import deepcopy
from .stage1 import (TeamSkillSchedulerV9, assert_paired, build_skill_capability_card_v9,
                     compare, require, digest, read, save_json, load_v9_policy, sha)
from .skill_tasks_v9 import opening_cell_from_label

def substitute(program,mapping):
    """Replace skill ids only. All conditions, groups, roles, goals and dwell are unchanged."""
    result=deepcopy(program)
    items=[result["default_fallback"]]+[a for r in result["tactical_rules"] for a in r["assignments"]]
    for a in items:
        seen=set()
        while a["skill_id"] in mapping:
            sid=a["skill_id"]
            require(sid not in seen,"cyclic skill lineage")
            seen.add(sid)
            a["skill_id"]=mapping[sid]
    return result

def effect(after,before):
    assert_paired(before,after)
    return compare(after["outcomes"],before["outcomes"])

class TracingScheduler(TeamSkillSchedulerV9):
    """Summarize executed skill switches, local vitality and primitive actions, never hidden enemy state."""
    def __init__(self,*args,**kwargs):
        self.traces={}
        self.last={}
        super().__init__(*args,**kwargs)

    def reset_env(self,w,obs=None,avail=None):
        self.traces[w]=[]
        self.last[w]=None
        super().reset_env(w,obs,avail)

    def plan_step_assignments(self,w,obs,avail):
        out=super().plan_step_assignments(w,obs,avail)
        st,sids,roles,goals=out[:4]
        live=tuple((i,sids[i],roles[i],goals[i]) for i,x in enumerate(st['alive']) if x)
        signature=(st["phase"],live)
        if self.last.get(w)!=signature or st["step_idx"]%8==0:
            self.last[w]=signature
            self.traces[w].append(dict(t=st["step_idx"],phase=st["phase"],assignment=live,
                vit=[round(float(v),2) for v in st["vit"]],spread=round(float(st["live_spread"]),2),
                visible=int(st["n_enemies_visible"]),isolated=st["isolated_ally_id"] is not None,
                low_enemy=bool(st["low_hp_enemy_visible"])))
        return out

    def act(self,obs_batch,avail_batch,env_indices,deterministic=True):
        actions=super().act(obs_batch,avail_batch,env_indices,deterministic)
        for w,a in zip(env_indices,actions):
            trace=self.traces[int(w)]
            if trace and "actions" not in trace[-1]:
                trace[-1]["actions"]=[int(x) for x in a]
        return actions

    def get_env_telemetry(self,env_idx):
        return dict(super().get_env_telemetry(env_idx),switch_trace=self.traces.get(int(env_idx),[]))

def evaluate(vec,panel,program,slots,ckpt,device,path):
    require(panel["sha256"] in vec.dev_hashes, "No test panel in development")
    key=digest([panel["sha256"],program,slots,sha(ckpt)])
    if path.exists():
        d=read(path)
        require(d.get("signature")==key,"cached evaluation identity changed: "+str(path))
    else:
        runner=TracingScheduler(program,slots,load_v9_policy(ckpt,device)[0].eval(),vec.n_envs,device,race="protoss")
        d=vec.evaluate_panel(panel,runner,column="dev_eval")
        d["signature"]=key
    assert_paired(d,d)
    require(d["panel_sha256"]==panel["sha256"] and d["n"]==panel["n_episodes"],"panel mismatch")
    for e in d["episodes"]:
        t=e["planner_telemetry"]
        require(t["switch_trace"] and t["backbone_agent_steps"]==0 and
                set(t["skill_step_counts"])<=set(slots) and
                sum(t["skill_step_counts"].values())==t["total_alive_agent_steps"]>0,"skill coverage")
    if not path.exists():
        save_json(path,d)
        print("[DEV]",path.parent.name,path.name,d["wins"],"/",d["n"],flush=True)
    return d

def snippets(treatment,control,sid):
    """One save and one loss if present, with actual actions near the first invocation."""
    assert_paired(treatment,control)
    out={}
    for a,b in zip(treatment['episodes'],control['episodes']):
        direction="saved" if a['won'] else "lost"
        if direction in out or a["won"]==b["won"]:
            continue
        trace=a["planner_telemetry"].get("switch_trace",[])
        i=next((j for j,f in enumerate(trace) if any(e[1]==sid for e in f['assignment'])),None)
        if i is None:
            continue
        out[direction]=dict(cell=opening_cell_from_label(a['opening_regime']),
            trace=trace[max(0,i-1):i+2],episode_length=a["ep_len"],
            first_death=a['diag']['first_death_step'],parent_first_death=b['diag']['first_death_step'])
    return out

def capability(active,parent,new,sid,meta,ckpt):
    def card(ref,test,name):
        return build_skill_capability_card_v9(ref,test,sid,meta["archetype"],policy_sha=sha(ckpt),
            reference_name=name,probe_description="same checkpoint; paired deployments")
    joint=card(active,new,"prior_program")
    marginal=card(parent,new,"parent_with_identical_groups_and_goals")
    routing=effect(parent,active)
    require(joint['paired_vs_reference']['net']==routing['net']+marginal['paired_vs_reference']['net'],"inconsistent paired net")
    return dict(joint_deployment=joint,learned_slot=marginal,role_and_timing=routing,
                examples=snippets(new,parent,sid),parent=meta["task"]["parent_skill_id"])
