"""Compare the frozen GLM prediction to the ordinary PPO arms on held-out scenes."""
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent / 'evaluation'

def read(path):
    return json.loads(path.read_text())

def measures(arm, scene):
    folder = EVAL/'games'/'fresh'/arm/f'scene-{scene:03d}'
    receipt = read(folder/'completed.json')
    attempt = folder/f"attempt-{receipt['attempt']}"
    result = read(attempt/'result.json')
    assert result['episode']['complete']
    with gzip.open(attempt/'trajectory.jsonl.gz','rt') as data:
        rows = [json.loads(line) for line in data]
    totals = Counter(games=1, wins=int(result['episode']['outcome']=='win'))
    seen = set()
    for idx, row in enumerate(rows):
        if not row['route_eligible'] or row['invocation'] in seen:
            continue
        seen.add(row['invocation'])
        end_hp = rows[min(idx + 3, len(rows)-1)]['ally_hp_after'][row['owner']]
        totals.update(opps=1, hp_change=end_hp - row['owner_hp_before'])
        for after in rows[idx+1:idx+4]:
            if after['invocation'] != row['invocation'] or after['owner'] != row['owner']:
                break
            if after['return_eligible'] and after['owner_action']==row['target']+6 and after['bound_attack_reset'] and after['native_submissions'][row['owner']]=='accepted':
                totals.update(returns=1, survives_return=int(end_hp>0))
                break
    return totals

def evaluate():
    comparison = read(EVAL/'fresh_results.json')
    assert comparison['scenes']==48 and comparison['games']==432
    columns = ('wins','games','hp_change','opps','survives_return','returns')
    boot = np.random.default_rng(198713).integers(0,48,size=(20000,48))
    arrays = []
    for kind in ('revised','control'):
        records = []
        for scene in range(1,49):
            total = Counter()
            for seed in (171,172,173):
                total.update(measures(f'{kind}_{seed}',scene))
            records.append([total[k] for k in columns])
        arrays.append(np.asarray(records,float))
    report = {}
    for name,n,d in [('wins_per_game',0,1),('four_step_health_change_per_opportunity',2,3),('four_step_survival_given_explicit_return',4,5)]:
        estimates = [a[:,n].sum()/a[:,d].sum() for a in arrays]
        differences = [a[boot,n].sum(axis=1)/a[boot,d].sum(axis=1) for a in arrays]
        ci = np.quantile(differences[0]-differences[1],(.025,.975)).tolist()
        report[name] = dict(guided=float(estimates[0]),ordinary=float(estimates[1]),diff=float(estimates[0]-estimates[1]),ci95=ci,
                            guided_denominator=int(arrays[0][:,d].sum()),ordinary_denominator=int(arrays[1][:,d].sum()))
    assert abs(report['wins_per_game']['diff']-comparison['pairs']['revised_minus_control']['win']['diff']) < 1e-8
    output = dict(scope='Prespecification after the GLM contract and before new confirmation: paired comparison with ordinary PPO. Track health change from opportunity start through the same fourth decision across skills; survival given explicit return is descriptive and depends on the opportunities each policy visits.',directional_test=report,
                  both_nominally_improved=all(report[k]['diff']>0 for k in ('wins_per_game','four_step_health_change_per_opportunity')))
    with (HERE/'fresh_prediction.json').open('x') as stream:
        json.dump(output,stream,indent=2,ensure_ascii=False);stream.write('\n')

if __name__=='__main__':
    evaluate()
