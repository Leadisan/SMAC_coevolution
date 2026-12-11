"""Audited single-anchor timing labels and small JSON-only learning baselines.

Development outcomes alone select models. Whole episodes, including no-anchor
and aborted-delay episodes, remain the evaluation denominator.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from skill_evolution.round2 import audit as core

BRANCHES = ('skip', 'now', 'd2', 'd4')
DELAYS = (None, 0, 2, 4)
DELAYS_BY_ARM = dict(zip(BRANCHES, DELAYS))
MODEL_ARMS = ('skip', 'best_fixed', 'paired_tree', 'random', 'imitation')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _require(condition, message):
    core.require(condition, 'timing: ' + message)


def trace_episode(run, ep):
    events = [e for e in run['events'] if e.get('episode') == ep]
    record = run['episodes'][ep-1]
    starts = [e for e in events if e['event'] == 'episode_started']
    ends = [e for e in events if e['event'] == 'episode_completed']
    _require(len(starts) == len(ends) == 1, 'episode boundary count')
    _require(all(ends[0].get(k) == v for k,v in record.items()), 'episode end record mismatch')
    _require(all(starts[0][k] == record[k] for k in ('scenario_sha256','initial_state_sha256')), 'start identity')
    obs = core.indexed(events, 'skill_observation')
    decisions = core.indexed(events, 'skill_step')
    steps = core.indexed(events, 'step', -1)
    _require(obs.keys() == decisions.keys() == steps.keys(), 'step coverage')
    _require(len(steps) == record['steps'] > 0, 'step count')
    _require([s for s,e in steps.items() if e['terminated']] == [len(steps)-1], 'terminal location')
    _require(core.close(sum(e['reward'] for e in steps.values()), record['reward']), 'reward sum')
    n = run['manifest']['env_args']['capability_config']['n_units']
    interval = run['manifest']['env_args']['step_mul']
    timing, anchors, windows, end_rows, command_failures = {}, [], [], [], []
    anchor = None
    chosen = None
    loop = starts[0]['game_loop']
    for s,event in steps.items():
        payload,decision = obs[s]['payload'],decisions[s]
        t = decision.get('h1_timing')
        _require(t is not None, 'missing h1_timing')
        timing[s] = t
        _require(t['step'] == s, 'timing step')
        _require(event['game_loop'] == payload['state']['game_loop'] == decision['game_loop'] == loop, 'clock correspondence')
        _require(t['state_input_sha256'] == core.digest(payload), 'state input hash')
        _require(t['selected_actions'] == event['actions'], 'selected/final actions')
        core.legal_actions(event['actions'],payload,n)
        core.legal_actions(t['baseline_actions'],payload,n)
        feedback = event['feedback']
        _require(feedback['response_mapping'] == 'exact', 'response mapping')
        _require(feedback['from_game_loop'] == loop and feedback['to_game_loop'] == loop+interval, 'response clock')
        for i,action in enumerate(event['actions']):
            _require(feedback['actors'][f'u{i}']['requested_action_id'] == str(action), 'requested/final action')
        loop += interval
        if t['anchor_now']:
            _require(anchor is None, 'more than one anchor')
            anchor,chosen = t['anchor'],t['chosen_delay']
            _require(chosen in DELAYS and (chosen is None or type(chosen) is int), 'chosen delay')
            _require(anchor['step'] == s and anchor['game_loop'] == payload['state']['game_loop'], 'anchor timing')
            _require(anchor['memory_sha256'] == t['memory_sha256'], 'anchor memory')
            _require(anchor['state_input_sha256'] == t['state_input_sha256'], 'anchor state')
            _require(anchor['local_feature_sha256'] == core.digest(anchor['features']), 'feature hash')
            _require(all(type(v) in (int,float) and math.isfinite(v) for v in anchor['features'].values()), 'nonfinite feature')
            # Recompute from the frozen public extractor rather than trusting a
            # self-consistent hash of an accidentally leaked feature vector.
            from skill_evolution.timing_study.runtime import local_features
            _require(anchor['features'] == local_features(payload,anchor['actor'],anchor['target']), 'local feature recomputation')
            anchors.append(s)
        _require(t['anchor'] == anchor, 'anchor changed after binding')
        _require(t['chosen_delay'] == chosen, 'choice changed after anchor')
        window = t['window']
        if window is None:
            _require(event['actions'] == t['baseline_actions'], 'outside-window action modification')
        else:
            _require(anchor is not None and chosen is not None, 'window without invocation')
            _require(not end_rows, 'window after end')
            _require(window['slot'] == len(windows)+1 <= 4 and window['max_slots'] == 4, 'window slot')
            _require(s == anchor['step'] + chosen + len(windows), 'fixed-delay contiguous window')
            _require(window['controlled_units'] == [anchor['actor']] and window['target'] == anchor['target'], 'actor/target drift')
            _require(window['baseline_actions'] == t['baseline_actions'] and window['selected_actions'] == event['actions'], 'window actions')
            changed = [f'u{i}' for i,(a,b) in enumerate(zip(t['baseline_actions'],event['actions'])) if a != b]
            _require(changed == window['changed_units'] and set(changed) <= {anchor['actor']}, 'changed scope')
            actor = anchor['actor']
            _require(event['actions'][int(actor[1:])] == 6+int(anchor['target'][1:]), 'fixed attack target action')
            response = feedback['actors'][actor]
            if response['submission'] != 'accepted' or response.get('observation_errors'):
                command_failures.append({'step':s,'actor':actor,'feedback':response})
            windows.append(s)
        if t['end'] is not None:
            _require(not end_rows and anchor is not None, 'duplicate or unanchored end')
            _require(t['end']['slots'] == len(windows), 'end slot count')
            _require(bool(t['end']['started']) == bool(windows), 'end started flag')
            if not windows:
                _require(chosen is not None and s == anchor['step']+chosen, 'abort outside launch deadline')
            else:
                _require(s in (windows[-1],windows[-1]+1), 'end timing')
            end_rows.append({'step':s,**t['end']})
    if anchor is not None and chosen is None:
        _require(not windows and not end_rows, 'skip has execution')
    if windows and not end_rows:
        _require(windows[-1] == len(steps)-1, 'unterminated window before episode end')
    return {'record':record,'start':starts[0],'observations':obs,'decisions':decisions,'steps':steps,
            'timing':timing,'anchor':anchor,'chosen_delay':chosen,'window_steps':windows,
            'end':end_rows[0] if end_rows else None,'command_failures':command_failures}


def audit_runs(folder, arms=BRANCHES):
    folder = Path(folder).resolve()
    runs = {arm:core.load_run(folder/arm) for arm in arms}
    base = runs['skip']
    provenance = {}
    for arm,run in runs.items():
        _require(run['manifest'] == base['manifest'], 'manifest mismatch')
        for key in ('manifest_sha256','source_hashes','versions','env_args','skill_parameters'):
            _require(run['run'][key] == base['run'][key], 'run metadata mismatch: '+key)
        meta,bmeta = run['run']['timing_experiment'],base['run']['timing_experiment']
        _require(meta['arm'] == arm, 'arm identity')
        for key in ('protocol_sha256','split','source_hashes','model_sha256'):
            _require(meta.get(key) == bmeta.get(key), 'experiment metadata mismatch: '+key)
        provenance[arm] = {name:sha(folder/arm/name) for name in ('run.json','summary.json','manifest.json','episodes.json','events.jsonl')}
    groups = []
    for index in range(len(base['episodes'])):
        ep = index+1
        traces = {arm:trace_episode(run,ep) for arm,run in runs.items()}
        bt = traces['skip']
        for arm,t in traces.items():
            _require(t['start'] == bt['start'], 'initial state mismatch')
            _require(t['anchor'] == bt['anchor'], 'common anchor mismatch')
            _require(t['record']['scenario_sha256'] == bt['record']['scenario_sha256'], 'scenario mismatch')
            # Every pre-launch step, including the whole delayed waiting
            # interval, must remain BASE. With no launch at all (skip, absent
            # anchor, launch abort or terminal while waiting), the entire
            # trajectory must remain identical to BASE.
            upto = t['window_steps'][0] if t['window_steps'] else len(bt['steps'])-1
            if not t['window_steps']:
                _require(len(t['steps']) == len(bt['steps']), 'no-launch trajectory length differs')
            _require(upto < len(bt['steps']) and upto < len(t['steps']), 'pre-launch prefix exceeds episode')
            for step in range(upto+1):
                _require(t['observations'][step] == bt['observations'][step], 'common-prefix observation mismatch')
                _require(t['timing'][step]['memory_sha256'] == bt['timing'][step]['memory_sha256'], 'common-prefix memory mismatch')
                if not t['window_steps'] or step < upto:
                    _require(t['steps'][step] == bt['steps'][step], 'common-prefix action/feedback mismatch')
            if arm in DELAYS_BY_ARM and t['anchor'] is not None:
                _require(t['chosen_delay'] == DELAYS_BY_ARM[arm], 'forced branch delay mismatch')
            if not t['window_steps']:
                _require(t['record']['outcome'] == bt['record']['outcome'], 'no-launch outcome mismatch')
        wins = {arm:int(t['record']['outcome']=='win') for arm,t in traces.items()}
        groups.append({'episode':ep,'scenario_sha256':bt['record']['scenario_sha256'],
                       'initial_state_sha256':bt['record']['initial_state_sha256'],
                       'anchor':bt['anchor'],'features':bt['anchor']['features'] if bt['anchor'] else None,
                       'wins':wins,'delta':{arm:wins[arm]-wins['skip'] for arm in arms if arm!='skip'},
                       'arms':{arm:{'outcome':t['record']['outcome'],'steps':t['record']['steps'],
                                    'chosen_delay':t['chosen_delay'],'window_slots':len(t['window_steps']),
                                    'end':t['end'],'command_failures':t['command_failures']} for arm,t in traces.items()}})
    return {'status':'complete','evidence':'matched_observed_prefix, not full engine-state cloning',
            'runs':str(folder),'provenance':provenance,'protocol_sha256':base['run']['timing_experiment']['protocol_sha256'],
            'split':base['run']['timing_experiment']['split'],'arms':list(arms),'groups':groups}


def fit_tree(rows, features, width, depth=2, min_leaf=4):
    """Deterministic shallow multi-output CART over independent episode rows."""
    if not rows:
        return {'value':[0.]*width,'samples':0}
    mean = [statistics.mean(row['y'][i] for row in rows) for i in range(width)]
    node = {'value':mean,'samples':len(rows)}
    def error(data):
        return sum(sum(row['y'][i]**2 for row in data)-sum(row['y'][i] for row in data)**2/len(data) for i in range(width))
    parent_error = error(rows)
    best = None
    if depth > 0 and len(rows) >= 2*min_leaf and parent_error > 1e-12:
        for feature in features:
            values = sorted({row['x'][feature] for row in rows})
            for low,high in zip(values,values[1:]):
                threshold = (low+high)/2
                left = [row for row in rows if row['x'][feature] <= threshold]
                right = [row for row in rows if row['x'][feature] > threshold]
                if min(len(left),len(right)) < min_leaf:
                    continue
                candidate = (error(left)+error(right),feature,threshold)
                if best is None or candidate < best[:3]:
                    best = (*candidate,left,right)
    if best is not None and parent_error-best[0] > 1e-12:
        _,feature,threshold,left,right = best
        node.update(feature=feature,threshold=threshold,
                    left=fit_tree(left,features,width,depth-1,min_leaf),
                    right=fit_tree(right,features,width,depth-1,min_leaf))
    return node


def predict_leaf(tree, features):
    node = tree
    while 'feature' in node:
        node = node['left'] if features[node['feature']] <= node['threshold'] else node['right']
    return node


def paired_choice(tree, features, threshold):
    node = predict_leaf(tree,features)
    if node['samples'] < 4 or max(node['value']) <= threshold:
        return None
    return (0,2,4)[max(range(3),key=lambda i:node['value'][i])]


def branch_for_delay(delay):
    return BRANCHES[DELAYS.index(delay)]


def choose(model, arm, features, rng=None):
    if arm == 'skip': return None
    if arm == 'best_fixed': return model['best_fixed']['delay']
    if arm == 'paired_tree': return paired_choice(model['paired_tree']['tree'],features,model['paired_tree']['threshold'])
    if arm == 'imitation':
        leaf = predict_leaf(model['imitation']['tree'],features)
        if leaf['samples'] < 4: return None
        return DELAYS[max(range(4),key=lambda i:leaf['value'][i])]
    if arm == 'random':
        if rng is None: raise ValueError('Random assignment requires a dedicated frozen-seed RNG')
        value = rng.random()
        cumulative = 0.
        for delay,probability in zip(DELAYS,model['random']['probabilities']):
            cumulative += probability
            if value < cumulative: return delay
        return DELAYS[-1]
    raise ValueError(arm)


def fit_from_audit(audit):
    _require(audit['arms'] == list(BRANCHES), 'fitting requires four forced branches')
    _require(audit['split'] == 'development', 'fitting only accepts development split')
    groups = audit['groups']
    _require(len(groups) == 32, 'pilot requires 32 development scenario groups')
    _require(len({g['scenario_sha256'] for g in groups}) == len(groups), 'duplicate development groups')
    train,validation = groups[:24],groups[24:]
    anchored = [g for g in train if g['features'] is not None]
    all_anchored = [g for g in groups if g['features'] is not None]
    # Schema-only inspection cannot introduce validation outcome labels into
    # fitting; an empty training set remains a zero-support skip model.
    feature_names = sorted(all_anchored[0]['features']) if all_anchored else []
    _require(all(sorted(g['features']) == feature_names for g in groups if g['features'] is not None), 'feature schema drift')
    rows = [{'x':g['features'],'y':[g['delta'][arm] for arm in BRANCHES[1:]]} for g in anchored]
    tree = fit_tree(rows,feature_names,3)
    threshold_results = []
    for threshold in (0.,.05,.1):
        decisions = [paired_choice(tree,g['features'],threshold) if g['features'] is not None else None for g in validation]
        wins = sum(g['wins'][branch_for_delay(d)] for g,d in zip(validation,decisions))
        threshold_results.append({'threshold':threshold,'wins':wins,'assigned_calls':sum(d is not None for d in decisions)})
    chosen = max(threshold_results,key=lambda r:(r['wins'],-r['assigned_calls'],r['threshold']))
    success_rows = []
    for group in anchored:
        successes = [int(group['wins'][arm]) for arm in BRANCHES]
        if sum(successes):
            success_rows.append({'x':group['features'],'y':[v/sum(successes) for v in successes]})
    imitation = fit_tree(success_rows,feature_names,4)
    if not success_rows:
        imitation['value'] = [1.,0.,0.,0.]
    fixed_wins = {arm:sum(g['wins'][arm] for g in groups) for arm in BRANCHES}
    best = max(BRANCHES,key=lambda arm:fixed_wins[arm])
    validation_choices = [paired_choice(tree,g['features'],chosen['threshold']) for g in validation if g['features'] is not None]
    frequencies = Counter(validation_choices)
    probabilities = [frequencies[d]/len(validation_choices) for d in DELAYS] if validation_choices else [1.,0.,0.,0.]
    return {
        'version':1,'study':'H1_single_anchor_timing_pilot','feature_names':feature_names,
        'protocol_sha256':audit['protocol_sha256'],'analysis_source_sha256':sha(__file__),
        'development_groups':[g['scenario_sha256'] for g in groups],
        'training_groups':[g['scenario_sha256'] for g in train],
        'validation_groups':[g['scenario_sha256'] for g in validation],
        'training_anchored_groups':len(anchored),'validation_anchored_groups':len(validation_choices),
        'fit_status':'fitted' if len(anchored)>=4 else 'insufficient_training_anchor_support',
        'development_nonzero_delta_groups':sum(any(g['delta'][a]!=0 for a in BRANCHES[1:]) for g in groups),
        'paired_tree':{'tree':tree,'threshold':chosen['threshold'],'validation_selection':threshold_results,
                       'target':'W(delay)-W(skip)','max_depth':2,'min_leaf_groups':4},
        'best_fixed':{'arm':best,'delay':DELAYS_BY_ARM[best],'development_wins':fixed_wins,
                      'selection':'All 32 development groups; skip wins ties, then now, d2, d4'},
        'imitation':{'tree':imitation,'success_training_groups':len(success_rows),
                      'target':'Equal mass over successful branch timings within each training group; all-failure groups omitted; no paired gain labels',
                      'tie_order':list(BRANCHES),'max_depth':2,'min_leaf_groups':4},
        'random':{'seed':285001,'probabilities':probabilities,'delay_order':list(DELAYS),
                  'calibration':'Paired-tree validation choice distribution, conditional on anchor existence; independent RNG draw once per anchor in episode order',
                  'scope':'Matches expected intent/delay distribution, not realized launch frequency after waiting'},
        'boundaries':[
            'Anchor is first existing shot_commit eligibility; only 0/2/4/skip after that event are studied, not earlier generic timing.',
            'Trigger inputs are actor-local/legal-menu features, but BASE, anchor detection, target binding and executor retain shared observations.',
            'Thirty-two development and thirty-two test groups constitute a pilot, not a powered five-percentage-point superiority claim.',
            'No-anchor, delayed-death, invalid-target and terminal-before-launch episodes remain in full-game outcomes.',
        ],
    }


def paired_summary(groups, candidate, reference):
    differences = [g['wins'][candidate]-g['wins'][reference] for g in groups]
    good,bad = differences.count(1),differences.count(-1)
    n = len(differences); discordant=good+bad
    rng = random.Random(20261109)
    boot = sorted(statistics.mean(rng.choices(differences,k=n)) for _ in range(5000)) if discordant else []
    return {'reference':reference,'candidate':candidate,'groups':n,
            'reference_wins':sum(g['wins'][reference] for g in groups),
            'candidate_wins':sum(g['wins'][candidate] for g in groups),
            'gained':good,'lost':bad,'delta_win_rate':statistics.mean(differences),
            'exploratory_paired_bootstrap_95':[boot[125],boot[4874]] if boot else None,
            'one_sided_exact_discordance_p':sum(math.comb(discordant,k) for k in range(good,discordant+1))/2**discordant if discordant else 1.,
            'note':'Descriptive pilot; a degenerate bootstrap is omitted and no multiplicity-adjusted general superiority claim is made.'}


def evaluate_from_audit(audit,model):
    _require(audit['split'] == 'holdout', 'evaluation requires holdout split')
    _require(audit['arms'] == list(MODEL_ARMS), 'heldout arm set/order')
    groups = audit['groups']
    _require(not {g['scenario_sha256'] for g in groups} & set(model['development_groups']), 'heldout leakage')
    decisions = {}
    for arm in MODEL_ARMS:
        counts = Counter()
        rng = random.Random(model['random']['seed']) if arm == 'random' else None
        for group in groups:
            observed = group['arms'][arm]['chosen_delay']
            expected = choose(model,arm,group['features'],rng) if group['features'] is not None else None
            _require(observed == expected, 'executed decision differs from frozen model: '+arm)
            counts['no_anchor' if group['features'] is None else branch_for_delay(observed)] += 1
        decisions[arm] = dict(counts)
    return {'status':'complete','outcome_unit':'independent scenario, full terminal outcome including no invocation',
            'groups':len(groups),'anchors':sum(g['features'] is not None for g in groups),
            'wins':{arm:sum(g['wins'][arm] for g in groups) for arm in MODEL_ARMS},
            'decision_counts':decisions,
            'executed_call_counts':{arm:sum(g['arms'][arm]['window_slots']>0 for g in groups) for arm in MODEL_ARMS},
            'primary_comparisons':[paired_summary(groups,'paired_tree',ref) for ref in ('skip','best_fixed')],
            'secondary_comparisons':[paired_summary(groups,'paired_tree',ref) for ref in ('random','imitation')],
            'claim':'Limited single-anchor local-input-trigger pilot under a shared controller; H2 and H3 are not tested.'}


def _write(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as stream:
        json.dump(data,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--model',type=Path,help='Evaluate heldout runs against an existing frozen model; absent means fit development')
    parser.add_argument('--audit-only',action='store_true',help='Write a four-branch audit without fitting, including smoke runs')
    args=parser.parse_args()
    arms=MODEL_ARMS if args.model else BRANCHES
    audit=audit_runs(args.runs,arms)
    if args.audit_only:
        data=audit
    elif args.model:
        model=core.read(args.model)
        data={'audit':audit,'evaluation':evaluate_from_audit(audit,model),'model_sha256':sha(args.model)}
    else:
        data=fit_from_audit(audit)
        data['development_audit']=audit
    _write(args.output,data)
    summary = ({'status':data['status'],'split':data['split'],'groups':len(data['groups'])} if args.audit_only else
               data['evaluation'] if args.model else {k:data[k] for k in ('training_anchored_groups','validation_anchored_groups','best_fixed','random')})
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
