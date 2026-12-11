"""Compact frozen development evidence and detailed equivalent for the fresh test."""
from collections import Counter
from pathlib import Path
import sys
from prepare import arm_for, actor_seeds, HERE, KINDS, PLANS, SEEDS, read, write, sha


def cards(split):
    audit = read(HERE/f'{split}_audit.json')
    arms = audit['arms']
    n = audit['unique_scenarios']
    out = {
        'split': split,'scenarios':n,'seeds':SEEDS,'rule_wins':arms['rule']['wins'],
        'games':audit['games'],'audited_replays':audit['native_replays_checked'],
        'definitions': 'Win counts are per seed across matched unique scenes. Local totals sum seed-scene observations in each arm. An eligible window has an earlier native-accepted own cooldown>8 move command and a later same-option ready (<=8) bound-target-legal step. Success = at least one own bound attack action plus observed owner cooldown reset in that window. Exit is the last owned decision, included. Enables no claim of target hit. Rule has zero actor overrides; its runtime observed shadow windows are not executed as actor interventions.',
        'arms': {},'paired':{},'source_sha256':sha(HERE/f'{split}_audit.json')}
    for plan in PLANS:
        for kind in KINDS:
            ids=[f'{plan}_{kind}_{s}' for s in actor_seeds(kind)]
            by_seed=[Counter(arms[a]['counts']) for a in ids]
            z=sum(by_seed,Counter())
            pairs=[audit['paired'][a+'-vs-rule'] for a in ids]
            group=f'{plan}_{kind}'
            out['arms'][group]={
                'wins':[arms[a]['wins'] for a in ids],
                'rule_gained_lost':[[p['gained'],p['lost']] for p in pairs],
                'certified_pre_move_steps':z['certified_pre_move_steps'],'certified_all_frozen_owned_steps':z['certified_base_steps'],
                'head_active_steps':z['head_executed_steps'],'head_changed_parent_argmax':z['head_diff_parent_argmax_steps'],
                'route_opportunity_windows':z['route_opportunity_windows'],'any_move_first_safer_opportunity':z['route_first_any_accepted'],
                'safer_move_first_safer_opportunity':z['route_first_safer_accepted'],'ever_safer_move_in_these_windows':z['route_window_ever_safer'],
                'success_eligible_after_first_move_displaced':[z['success_first_move_displaced'],z['eligible_first_move_displaced']],
                'success_eligible_after_first_move_no_displacement':[z['success_first_move_stationary'],z['eligible_first_move_stationary']],
                'invocations':z['invocations'],'no_invocation_games':z['no_invocations'],
                'move_windows':z['move_windows'],'eligible_windows':z['eligible_windows'],
                'successful_windows':z['successful_windows'],'accepted_successful_windows':z['accepted_successful_windows'],
                'per_seed_success_eligible_moved_invocations':[[b['successful_windows'],b['eligible_windows'],b['move_windows'],b['invocations']] for b in by_seed],
                'no_eligible_games':z['games_without_postmove_bound_opportunity'],
                'eligible_steps':z['eligible_steps'],'pre_exit_steps':z['eligible_pre_exit_steps'],'exit_steps':z['eligible_exit_steps'],
                'eligible_choice_counts':{k:z['eligible_'+k] for k in ('stop','move','bound_attack','other_attack','noop')},
                'first_eligible_choice_counts':{k:z['first_eligible_'+k] for k in ('stop','move','bound_attack','other_attack','noop')},
                'all_owner_choices':{k:z['owner_choice_'+k] for k in ('stop','move','bound_attack','other_attack','noop')},
                'hp_loss_per_owner_step':round(z['hp_loss_sum']/z['active_owner_steps'],6) if z['active_owner_steps'] else None
            }
            if kind!='parent':
                matched=[audit['paired'][a+'-vs-'+arm_for(plan,'parent',172)] for a in ids]
                certs=[q['first_divergence_certificate'] for game_list in matched for q in game_list['scenes'] if q['first_divergence_certificate']]
                out['arms'][group]['nonidentical_game_prefixes_vs_parent']=len(certs)
                out['arms'][group]['identical_complete_trajectories_vs_parent']=sum(p['equal_full_joint_actions'] for p in matched)
                out['arms'][group]['first_differences_with_verified_legitimate_return_and_equal_memory']=sum(c['legal_ready_bound_after_accepted_move'] for c in certs)
                out['arms'][group]['first_changes_parent_to_candidate']=dict(Counter(str(v['parent_action'])+'->'+str(v['candidate_action']) for v in certs))
                firsts=[q['first_matched_return'] for game_list in matched for q in game_list['scenes'] if q['first_matched_return']]
                first_scenes=[q['scene'] for game_list in matched for q in game_list['scenes'] if q['first_matched_return']]
                out['arms'][group]['first_matched_return_per_game']={'supported_unique_scenes':len(set(first_scenes)),
                    'eligible_seed_scene_pairs':len(firsts),'candidate_accepted_bound':sum(v['candidate_accepted_bound'] for v in firsts),
                    'parent_accepted_bound':sum(v['parent_accepted_bound'] for v in firsts),
                    'candidate_bound_reset':sum(v['candidate_bound_reset'] for v in firsts),
                    'parent_bound_reset':sum(v['parent_bound_reset'] for v in firsts)}
                assert len(certs)+out['arms'][group]['identical_complete_trajectories_vs_parent']==len(matched)*n
        for baseline in ('parent','control'):
            k=f'{plan}_revised_minus_{baseline}'
            ps=[audit['paired'][f'{plan}_revised_{s}-vs-{arm_for(plan,baseline,s)}'] for s in SEEDS]
            out['paired'][k]={'gained_lost':[[p['gained'],p['lost']] for p in ps],
                              'avg_win_difference':audit['scenario_clustered'][k]['mean'],
                              'fixed_seed_scenario_bootstrap95':audit['scenario_clustered'][k]['cluster_bootstrap_percentile95']}
    out['schedule_comparison']={k:{'delta':v['mean'],'fixed_seed_scenario_bootstrap95':v['cluster_bootstrap_percentile95']}
                                for k,v in audit['scenario_clustered'].items() if 'injured_minus_old' in k or k.startswith('interaction_')}
    write(HERE/f'{split}_cards.json',out)


if __name__=='__main__':
    cards(sys.argv[1])
