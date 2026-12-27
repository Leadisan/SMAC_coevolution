"""Recompute V4/V4.1 paired contrasts and held-out opening-rule diagnostics on saved runs."""
import hashlib
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from paper_coev.protocol import assert_paired

RUNS = ROOT / 'paper_coev/runs'
sources = {}


def load(version, path):
    fn = RUNS / f'bicoskill_{version}_s101' / path
    raw = fn.read_bytes()
    sources[str(fn.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def ev(version, tag, panel='confirm_test_300'):
    d = load(version, f'evals/{panel}__{tag}.json')
    assert d['outcomes'] == [ep['won'] for ep in d['episodes']]
    assert sum(d['outcomes']) == d['wins'] and len(d['episodes']) == d['n']
    assert d['n'] == int(panel.split('_')[-1])
    return d


def paired(a, b):
    assert_paired(a, b)
    assert a['panel_sha256'] == b['panel_sha256']
    assert all(e['opening_regime'] == f['opening_regime'] for e, f in zip(a['episodes'], b['episodes']))


def counts(x, y):
    assert len(x) == len(y)
    d = [j-i for i, j in zip(x, y)]
    s, l = d.count(1), d.count(-1)
    p = min(1., 2*sum(math.comb(s+l, k) for k in range(min(s,l)+1))/2**(s+l))
    return dict(n=len(x), before=sum(x), after=sum(y), saved=s, lost=l, net=s-l,
                delta_pp=100*(s-l)/len(x), exact_mcnemar_p=p)


def group(ep, key):
    o = ep['opening_regime']
    if key == 'roster':
        return o['melee_bucket'] + '__' + o['rare_flag']
    return o[key]


def contrast(a, b, key='spawn_layout'):
    paired(a, b)
    rows = {}
    for g in sorted({group(ep, key) for ep in a['episodes']}):
        idx = [i for i, ep in enumerate(a['episodes']) if group(ep, key)==g]
        rows[g] = counts(*[[v['outcomes'][i] for i in idx] for v in (a,b)])
    return dict(all=counts(a['outcomes'], b['outcomes']), by_group=rows)


def route_cv(a, b, key, tie_to_global=False):
    """Repeated 5-fold CV on dev only. Both full-policy outcomes exist per opening.
    Choose B only on a strict win-count advantage, ties go to A. No sequential stitching.
    """
    paired(a, b)
    assert a['n'] == 200
    x, y = a['outcomes'], b['outcomes']
    labels = [group(ep,key) for ep in a['episodes']]
    scores = []
    for seed in range(100):
        ids = list(range(len(labels)))
        random.Random(20261213+seed).shuffle(ids)
        static = route = 0
        for f in range(5):
            train = [i for j,i in enumerate(ids) if j%5 != f]
            delta = Counter()
            for i in train:
                delta[labels[i]] += y[i]-x[i]
            global_b = sum(delta.values()) > 0
            for i in ids[f::5]:
                static += y[i] if global_b else x[i]
                margin = delta[labels[i]]
                use_b = margin > 0 or (margin == 0 and tie_to_global and global_b)
                route += y[i] if use_b else x[i]
        scores.append((static, route))
    diff = [100*(r-s)/len(labels) for s,r in scores]
    return {'folds':5, 'repeats':len(scores), 'mean_global_wins':sum(s for s,r in scores)/len(scores),
            'mean_routed_wins':sum(r for s,r in scores)/len(scores), 'mean_delta_pp':sum(diff)/len(diff),
            'split_min_max_pp':[min(diff),max(diff)], 'splits_with_positive_delta':sum(d>0 for d in diff)}


def final(version, panel):
    key = 'P_mature__K_mature' if panel=='confirm_test_300' else version+'_full_1m'
    return ev(version,key,panel)


def audit():
    panels = ['confirm_test_300','test_in_dist_200','confirm_ood_spawn_150',
              'confirm_ood_roster_150','confirm_ood_scale_6v6_150']
    d = dict(scope='Post-hoc, one training seed. No new SC2 runs. All p-values exploratory and unadjusted.',
             version={}, panel_info={}, fixed_to_milestone={}, specialist_effect={})
    for p in panels:
        a, b = final('v4',p), final('v41',p)
        d['version'][p] = contrast(a,b)
        d['fixed_to_milestone'][p] = contrast(ev('v41','fixed_upper_400k',p),ev('v41','v41_full_400k',p))
        if '6v6' not in p:
            d['specialist_effect'][p] = contrast(ev('v41','v41_general_770k',p), b)
        d['panel_info'][p] = dict(
            layouts=dict(Counter(group(e,'spawn_layout') for e in b['episodes'])),
            spawns=dict(Counter(e['spec_meta']['spawn_kind'] for e in b['episodes'])),
            rare_counts=dict(Counter(group(e,'rare_count') for e in b['episodes'])),
            telemetry_count=sum('planner_telemetry' in e for e in b['episodes']))
    ee, em, me, mm, sh, general = [ev('v41', tag) for tag in (
        'P_early__K_early','P_early__K_mature','P_mature__K_early',
        'P_mature__K_mature','P_shuffled__K_mature','v41_general_770k')]
    d['mechanism'] = {name:contrast(a,b) for name,a,b in [
        ('old_library_change_plan',ee,me), ('mature_library_change_plan',em,mm),
        ('general_add_spread_regroup',em,general), ('then_switch_combat',general,mm),
        ('corrupted_to_true',sh,mm), ('same_win_count_distinct_policies',em,ev('v41','fixed_upper_400k'))]}
    d['interaction_pp'] = 100*((mm['wins']-em['wins'])-(me['wins']-ee['wins']))/ee['n']
    d['dev_probes'] = {}
    for v, left, right, key in [('v4','v4_bc','probe_fo','regime_4'),
                                ('v4','m1_combat_only','m1_plus_fo','regime_4'),
                                ('v4','m1_combat_only','m1_plus_pl','melee_bucket'),
                                ('v41','gen_combat_only','gen_plus_rg_all','spawn_layout'),
                                ('v41','gen_plus_rg_spread','spec_plus_rg_spread','roster')]:
        a,b = ev(v,left,'dev_200'),ev(v,right,'dev_200')
        d['dev_probes'][right] = contrast(a,b,key)
        if v=='v41':
            d['dev_probes'][right]['cv'] = route_cv(a,b,key)
            d['dev_probes'][right]['tie_to_global_cv'] = route_cv(a,b,key,True)
    d['cv_note'] = ('Exploratory routing diagnostic conditional on previously chosen checkpoints. '
                    'Same dev cases reused across splits. No training variance or unbiased test estimate.')
    fo=[ev('v4',k,'dev_200') for k in ('v4_bc','probe_fo','m1_combat_only','m1_plus_fo')]
    for other in fo[1:]:
        paired(fo[0],other)
    changes=[]
    for row in zip(*(q['episodes'] for q in fo)):
        if row[0]['regime_4']=='compact_with_rare':
            a,b,c,e=(q['won'] for q in row)
            changes.append((e-c)-(b-a))
    d['fanout_value_change'] = dict(n=len(changes), paired_difference_pp=100*sum(changes)/len(changes),
        case_delta_counts=dict(Counter(changes)),
        scope='V4 dev only. Same opening and fanout, different successor (BC vs trained).')
    state=load('v41','v41_state.json')
    m=state['budget']
    g=m['combat_general_ledger']
    s=m['combat_specialist_ledger']
    bare=m['bc_demo_steps']+m['regroup_steps']+g['ms_400k_combat']
    v4=load('v4','v4_state.json')['budget']
    peel=load('v4','skills/peel/step_ledger.json')
    assert peel['skill_steps']==v4['peel_steps']
    d['budgets'] = dict(v4=v4,v41=m, v4_peel_warmup=peel['warmup_steps'],
        v4_including_peel_warmup=v4['combat_closed_loop_ledger']['total_real']+peel['warmup_steps'],
        v41_before_specialist=g['total_real_before_specialist'],
        v41_total=g['total_real_before_specialist']+s['combat_steps']+s['pre_option_steps'],
        v41_milestone_base=bare, v41_prefix_at_milestone=None,
        v41_milestone_proportional_estimate=bare+g['pre_option_steps']*g['ms_400k_combat']/g['combat_steps'])
    d['v41_plans']={t:load('v41',f'cards/plan_P_{t}.json') for t in ('early','mature','shuffled')}
    d['v41_cards']={t:load('v41',f'cards/card_{t}.json') for t in ('early','mature','shuffled')}
    d['tier1'] = {}
    for version,skill in [('v4','rg'),('v4','fo'),('v4','pl'),('v41','rg')]:
        for age in ['early','mature']:
            rec=load(version, f'evals/t1_{skill}_{age}.json')
            d['tier1'][f'{version}_{skill}_{age}']={k:rec[k] for k in ['n','skill_successes']}
    card = dict(
        scope="Retrospective V4.1, seed 101, dev_200 only. Not an independent test.",
        fixed_context="Protoss 5v5. Same chosen general checkpoint. Entire-policy opening choices only.",
        observed_group_fields=["spawn_layout", "melee_bucket", "rare_flag"],
        choices=[
            dict(A="general only", B="enable regroup if initial distance eligible, then general",
                 conditions=d['dev_probes']['gen_plus_rg_all']['by_group']),
            dict(A="spread-eligible regroup then general",B="spread-eligible regroup then specialist",
                 conditions=d['dev_probes']['spec_plus_rg_spread']['by_group'])],
        missing=["specialist without regroup", "alternative handover timings", "parallel role assignments"],
        warning="No evidence for changing mid-episode actions. Missing combinations require new matched evaluations.")
    (HERE/'dev_card.json').write_text(json.dumps(card,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    d['input_sha256']=sources
    return d


if __name__=='__main__':
    result=audit()
    (HERE/'audit.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print('Inputs checked:',len(sources))
    for label, rec in result['dev_probes'].items():
        print(label,rec['all'],rec.get('cv',''))
    print(result['panel_info'])
