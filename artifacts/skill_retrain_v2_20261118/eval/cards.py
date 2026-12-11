"""Compact frozen development evidence and detailed equivalent for the fresh test."""
from collections import Counter
from pathlib import Path
import sys
from prepare import HERE, KINDS, PLANS, SEEDS, read, write, sha


def cards(split):
    audit = read(HERE/f'{split}_audit.json')
    arms = audit['arms']
    n = audit['unique_scenarios']
    out = {
        'split': split,'scenarios':n,'seeds':SEEDS,'rule_wins':arms['rule']['wins'],
        'games':audit['games'],'audited_replays':audit['native_replays_checked'],
        'definitions': 'Win counts are per seed across matched unique scenes. Local totals sum seed-scene observations in each arm. An eligible window has an earlier own cooldown>8 move command and a later same-option ready (<=8) bound-target-legal step. Success = at least one own bound attack action plus observed owner cooldown reset in that window. Exit is the last owned decision, included. Enables no claim of target hit. Rule has zero actor overrides; its runtime observed shadow windows are not executed as actor interventions.',
        'arms': {},'paired':{},'source_sha256':sha(HERE/f'{split}_audit.json')}
    for plan in PLANS:
        for kind in KINDS:
            ids=[f'{plan}_{kind}_{s}' for s in SEEDS]
            by_seed=[Counter(arms[a]['counts']) for a in ids]
            z=sum(by_seed,Counter())
            pairs=[audit['paired'][a+'-vs-rule'] for a in ids]
            group=f'{plan}_{kind}'
            out['arms'][group]={
                'wins':[arms[a]['wins'] for a in ids],
                'rule_gained_lost':[[p['gained'],p['lost']] for p in pairs],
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
        for baseline in ('parent','control'):
            k=f'{plan}_revised_minus_{baseline}'
            ps=[audit['paired'][f'{plan}_revised_{s}-vs-{plan}_{baseline}_{s}'] for s in SEEDS]
            out['paired'][k]={'gained_lost':[[p['gained'],p['lost']] for p in ps],
                              'avg_win_difference':audit['scenario_clustered'][k]['mean'],
                              'fixed_seed_scenario_bootstrap95':audit['scenario_clustered'][k]['cluster_bootstrap_percentile95']}
    write(HERE/f'{split}_cards.json',out)


if __name__=='__main__':
    cards(sys.argv[1])
