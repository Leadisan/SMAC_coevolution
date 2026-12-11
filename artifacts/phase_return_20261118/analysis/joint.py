"""Pair whole-game outcomes and link the route and return evidence within individual calls."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(STUDY/'model'))
from development_feedback import read_game, SEEDS, GATES, KINDS

def summarize(rows):
    calls = defaultdict(list)
    for row in rows:
        if row['owner'] is not None:
            calls[row['invocation']].append(row)
    counts = Counter(invocations=len(calls))
    examples = []
    for invocation,window in calls.items():
        movement = next((r for r in window if r['route'] and r['route']['move_accepted']),None)
        if movement is None:
            continue
        counts['moved'] += 1
        eligible = [r for r in window if r['phase_eligible']]
        actual = bool(movement['route']['displaced'])
        lower = movement['route']['lower_move_accepted']
        observed_lower = movement['route']['same_roster_observed_lower'] is True
        masks = {'any':True,'displaced':actual,'safer_direction_displaced':actual and lower,
                 'safer_direction_displaced_observed_lower':actual and lower and observed_lower}
        for group, enabled in masks.items():
            if not enabled:
                continue
            counts[group+'_moves'] += 1
            if not eligible:
                continue
            counts[group+'_opps'] += 1
            if eligible[0]['owner_action'] == eligible[0]['bound_target_action']:
                counts[group+'_first_attack'] += 1
            fired = next((r for r in eligible if r['bound_attack_reset'] and r['native_submissions'][r['owner']]=='accepted'),None)
            if fired is None:
                continue
            counts[group+'_returns'] += 1
            if group=='safer_direction_displaced_observed_lower':
                examples.append(dict(invocation=invocation,owner=f"u{fired['owner']}",target=f"e{fired['target']}",
                                     move_step=movement['step'], move_direction=movement['owner_action'],
                                     start_exposure=movement['route']['standing_exposure'],
                                     observed_exposure=movement['route']['same_roster_observed_exposure'],
                                     return_step=fired['step'], cool_before=fired['owner_cd'],cool_after=fired['owner_cd_after']))
    return counts,examples

def interval(values, draws):
    values=np.array(values,dtype=float)
    return dict(estimate=round(float(values.mean()),5),scene_bootstrap95=np.round(np.quantile(values[draws].mean(axis=1),[.025,.975]),5).tolist())

def run(split,scenes):
    outcomes = {}
    metrics = {}
    examples = []
    selected = json.loads((STUDY/'model/deploy/frozen.json').read_text())['frozen_gate']
    for gate in GATES:
        for kind in KINDS:
            seeds = (172,) if kind=='parent' else SEEDS
            group = Counter()
            for seed in seeds:
                for scene in range(1,scenes+1):
                    rows,outcome = read_game(split,f'{gate}_{kind}_{seed}',scene)
                    counts, cases = summarize(rows)
                    group.update(counts)
                    outcomes[(scene,gate,kind,seed)] = int(outcome=='win')
                    for item in cases:
                        examples.append(dict(gate=gate,kind=kind,seed=seed,scene=scene,outcome=outcome,**item))
            metrics[gate+'_'+kind]=dict(group)
    def value(scene, gate, kind, seed):
        return outcomes[scene,gate,kind,172 if kind=='parent' else seed]
    def assess(contrast):
        deltas = [[sum(coef*value(scene,gate,kind,seed) for coef,gate,kind in contrast)
                   for seed in SEEDS] for scene in range(1,scenes+1)]
        return interval(np.mean(deltas,axis=1),draws)
    draws=np.random.default_rng(61491).integers(0,scenes,size=(20000,scenes))
    contrasts={}
    for kind in KINDS:
        contrasts[kind+'_P1_minus_P0'] = assess([(1,'injured',kind),(-1,'old',kind)])
    for other in ('control','parent'):
        contrasts['P1_minus_P0_interaction_revised_minus_'+other] = assess([(1,'injured','revised'),(-1,'old','revised'),(-1,'injured',other),(1,'old',other)])
        contrasts['selected_gate_revised_minus_'+other]=assess([(1,selected['revised'],'revised'),(-1,selected[other],other)])
    out=dict(split=split, scenes=scenes, counts=metrics, contrasts=contrasts,
             note='Fixed seed setting and 20,000 paired scene bootstrap replicates. Same native game is reused across head seeds for parent. All return numbers are commands plus cooldown evidence, not target-specific hits.',
             joint_examples=examples)
    (STUDY/'analysis'/f'{split}_joint.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':
    split=sys.argv[1]
    assert split in ('development','fresh')
    run(split,8 if split=='development' else 16)
