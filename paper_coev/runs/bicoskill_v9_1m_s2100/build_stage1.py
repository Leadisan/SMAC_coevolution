from pathlib import Path
import re
b=Path('paper_coev/coev_v8')
v=Path('paper_coev/coev_v9')
def version(s):
    s=s.replace('v8','v9').replace('V8','V9').replace('s2000','s2100').replace('gemini-4-neon-high','gpt-6.3-astra').replace('4-Neon-High','GPT 6.3 High')
    return re.sub(r'\b20(\d{6})\b',r'21\1',s)
for f in b.glob('*.py'):
    t=version(f.read_text())
    dest=v/version(f.name)
    if f.name=='run_v8_1m.py':
        t='"""V9 independent common skill training and disjoint evaluation manifests."""\n'+t[t.index('from __future__'):]
        t=t[:t.index('def ask_llm_v9')]+t[t.index('def eval_v9_program'):t.index('def llm_propose')]+t[t.index('def run_stage1'):t.index('def run_track_planonly')]
        t=t.replace('116_664, 116_664, 116_664','48_000, 48_000, 48_000').replace('66_672, 66_672, 66_664','135_336, 135_336, 135_328').replace('349,992 (~350K','144,000 (144K').replace('200,008 (~200K','406,000 (406K').replace('349,992 + 200,008','144,000 + 406,000')
        t=t.replace('                base_prog,\n                skill_to_slot,\n                list(BASE_NEURAL_SKILLS_V9),','                atomic_micro_train_program_v9(),\n                skill_to_slot,\n                list(BASE_NEURAL_SKILLS_V9[:4]),',1)
        t=t.replace('        model=MODEL,','''        model=MODEL, reasoning_effort="high",provider="codex", no_model_fallback=True,
        primary_contrast="bicoskill_v9_full vs decoupled paired blind_300, two-sided exact McNemar",
        same_initial_library=True, admission="dev only; blind panels never used in prompts",
        design="3 guided tasks + 3 replans vs autonomous exploration followed by 3 tactical analyses + 3 replans; audit actual tokens",
        stage1_workers=8, historical_inventory=ex.files,''')
        t=t.replace('total_rl_steps=','total_env_steps_including_bc=')
        t=t.replace('    # 5. P0 Audit','    require(kbase_steps == 450000, "inexact K_base budget")\n    # 5. P0 Audit')
        t=t.replace('    prepare(run_dir, execute=True)','    require(workers == 8, "V9 fixed worker count")\n    prepare(run_dir, execute=True)')
        t=t.replace('        require(int(tel.get("backbone_agent_steps"', '''        require(sum(tel["skill_step_counts"].values()) == tel["total_alive_agent_steps"], "incomplete coverage")
        require(set(tel["skill_step_counts"]) <= (set(skill_to_slot) if policy_ckpt is not None else set(PRIMITIVE_SKILLS_V9)), "unmapped skill")
        require(int(tel.get("backbone_agent_steps"''')
        t+='''
if __name__=="__main__":
    import sys
    torch.set_num_threads(1)
    if sys.argv[1]=="prepare":
        prepare()
    elif sys.argv[1]=="train":
        require(torch.cuda.is_available(), "CUDA required")
        run_stage1_kbase(torch.device("cuda:3"),8,80,DIR)
    else:
        raise ValueError(sys.argv)
'''
        dest=v/'stage1.py'
    if f.name=='trainer_v8.py':
        t=t.replace('loss_all = F.cross_entropy(ml.reshape(-1, n_act), ba.reshape(-1), reduction="none", label_smoothing=0.08)','''# Smooth only over legal actions. Unavailable actions have no finite targets.
            lp = F.log_softmax(ml, dim=-1)
            hard = -lp.gather(-1, ba.unsqueeze(-1)).squeeze(-1)
            legal = (bav > 0.5).float()
            smooth = -(lp * legal).sum(-1) / legal.sum(-1).clamp_min(1.)
            loss_all = (0.92 * hard + 0.08 * smooth).reshape(-1)''')
        t=t.replace('    final_ckpt = save_dir / "model_final.pt"','''    if total_native_steps != total_env_steps or dead_slots_in_mask:
        raise ValueError("Inexact interaction budget or invalid actor mask")
    if actor_updates < 1 or trainable_agent_steps_total < 1 or not math.isfinite(trainable_max_delta) or trainable_max_delta <= 0:
        raise ValueError("Cannot admit an inactive or unchanged skill")
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Nonfinite skill policy")
    final_ckpt = save_dir / "model_final.pt"''')
        t=t.replace('        skill_steps_total=dict(skill_steps_total),','''        skill_steps_total=dict(skill_steps_total),
        alive_agent_steps=int(sum(skill_steps_total.values())),
        eligible_actor_fraction=trainable_agent_steps_total/max(1,sum(skill_steps_total.values())),''')
        t=t.replace('    save_json(save_dir / "bc_receipt.json", rec)','    save_json(save_dir / "bc_metrics.json", rec)')
    if f.name=='skill_tasks_v8.py':
        t=t.replace('        self.unknown_disappears[w] = 0\n        self.confirmed_kills[w] = 0','        # Counts are cumulative for the training receipt. Only reset episode-local slots.')
        t=t[:t.index('    if str(task["target_group"]) != "remaining_allies"')]+'''    return dict(rule_id=f"trial_{skill_id}"[:48], when=when, assignments=assigns, overlay=True)


'''+t[t.index('def insert_trial_rule'):]
        t=t[:t.index('    # Place pre_contact')]+'''    # An intervention may not delete or replace any background rule.
    prog["tactical_rules"] = [rule, *prog["tactical_rules"]]
'''+t[t.index('    return prog',t.index('    # Place pre_contact')):]
        t=t.replace('    tg = str(task["target_group"])','''    if task["active_phase"]=="pre_contact" and any(th[k] for k in ("require_pressured_ranged","require_low_hp_enemy","require_enemy_splash_or_clump")):
        raise ValueError("Pre-contact cannot require enemy visibility")
    tg = str(task["target_group"])
    if "pressured" in tg and not th["require_pressured_ranged"]:
        raise ValueError("A pressure target needs a pressure trigger")
    if "isolated" in tg and not th["require_isolated_ally"]:
        raise ValueError("An isolated target needs its trigger")
    if tg == "remaining_allies" and task["partner_group"]!="none":
        raise ValueError("Partner would always be empty")
    if sum(task["reward_weights"].values())<=0:
        raise ValueError("Missing subgoal reward")''')
    if f.name=='scheduler_v8.py':
        t=t.replace('        self.rules = self.program["tactical_rules"]','''        self.overlays = [r for r in self.program["tactical_rules"] if r.get("overlay")]
        self.rules = [r for r in self.program["tactical_rules"] if not r.get("overlay")]''')
        t=t.replace('        for r in self.rules:\n            for a in r["assignments"]:', '        for r in self.rules + self.overlays:\n            for a in r["assignments"]:')
        t=t.replace('        # Update repeatable skill invocation','''        # Targeted skill trials override only the specified groups. Preserve dwell and
        # every uninvolved unit's skills, roles and goals, including empty-target cases.
        for overlay in reversed(self.overlays):
            ok, pr = rule_matches_live_state_v9(overlay["when"], st)
            if not ok:
                continue
            sentinel = dict(self.fallback, skill_id="_inherit")
            first = dict(overlay, assignments=overlay["assignments"][:1])
            if not any(s != "_inherit" for s in resolve_group_assignments_v9(first,sentinel,st,pr)[0]):
                continue
            sub, sr, sg = resolve_group_assignments_v9(overlay,sentinel,st,pr)
            self.rule_steps[w][overlay["rule_id"]] += 1
            for i, sid in enumerate(sub):
                if sid != "_inherit":
                    skill_ids[i], roles[i], goal_modes[i] = sid,sr[i],sg[i]

        # Update repeatable skill invocation''')
        t=t.replace('backbone_agent_steps=0,  # Explicit invariant: ZERO monolithic backbone!', 'backbone_agent_steps=int(self.total_alive_agent_steps[w]-sum(c for s,c in self.skill_steps[w].items() if s in self.skill_to_slot or s in PRIMITIVE_SKILLS_V9)),')
    dest.write_text(t)
