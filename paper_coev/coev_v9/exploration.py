"""Non-LLM exploration with a fixed repertoire and data-dependent niche priorities."""
from .skill_tasks_v9 import autonomous_qd_task_v9,validate_skill_task_v9,opening_cell_from_label,CELLS
from .stage1 import require

def propose_auto(active,skills,used):
    losses=[e for e in active["episodes"] if not e["won"]]
    rank=sorted(CELLS,key=lambda c:(-sum(opening_cell_from_label(e['opening_regime'])==c for e in losses),c))
    # Signals are a heuristic and use development episodes only. No language-model input.
    def rate(test):
        return sum(bool(test(e)) for e in losses)/max(1,len(losses))
    tasks=[autonomous_qd_task_v9(i,active,skills) for i in (1,2,3)]
    tasks[0].update(goal_mode="team_centroid",role="regroup")
    scores={
        "isolated_ally_rescue":rate(lambda e:e['opening_regime']['max_ally_spread']>5),
        "pursuit_and_hold":rate(lambda e:any(t["low_enemy"] for t in e["planner_telemetry"]["switch_trace"])),
        "cooldown_kite_tempo":rate(lambda e:e["diag"]["first_death_step"]<=17),
        "peel_and_cover_retreat":rate(lambda e:"sk_peel_cover" in e["planner_telemetry"]["skill_step_counts"]),
        "antisplash_spread":rate(lambda e:e["diag"]["multi_drop_steps"]>0),
        "focus_burst":rate(lambda e:e["bd"]["focus_conc"]<.5),
        "regroup_and_form":rate(lambda e:e["bd"]["engage_spread"]>.5),
        "frontline_screen_division":rate(lambda e:e['opening_regime']['melee_count']>=3),
    }
    for arch,parent,target,partner,role,goal,phase in [
        ("peel_and_cover_retreat","sk_peel_cover","pressured_ranged","nearest_melee_to_pressured","peel","safe_retreat_vec","any"),
        ("antisplash_spread","sk_antisplash_spread","all_ranged","none","ranged_dps","flank_spread","first_contact"),
        ("focus_burst","sk_focus_fire","all_ranged","none","ranged_dps","weakest_enemy","first_contact"),
        ("regroup_and_form","sk_regroup_form","all_ranged","all_melee","regroup","ranged_anchor","pre_contact"),
        ("frontline_screen_division","sk_frontline_screen","all_melee","none","frontline","frontline_intercept","first_contact")]:
        t=dict(tasks[2],behavior_archetype=arch,skill_name="auto_"+arch,parent_skill_id=parent,
               target_group=target,partner_group=partner,role=role,goal_mode=goal,active_phase=phase,target_cells=rank[:2],
               need="Address the highest unvisited loss signature in development play.",
               expected_tactical_change="Improve matched team outcomes over the corresponding parent skill.")
        t["trigger_hints"]=dict(t["trigger_hints"],require_pressured_ranged=target=="pressured_ranged")
        tasks.append(t)
    from .measure import feasible
    valid=[t for t in tasks if t["behavior_archetype"] not in used and feasible(t,active)]
    require(valid,"empty autonomous repertoire")
    task=max(valid,key=lambda t:scores[t["behavior_archetype"]])
    validate_skill_task_v9(task,skills)
    return task,scores
