"""Descriptive paired scene-cluster intervals for local rates across three fixed seeds."""
import sys
import numpy as np
from prepare import actor_seeds, HERE, KINDS, PLANS, SEEDS, read, write, sha


METRICS = {
    'any_move_at_first_safer_opportunity':('route_first_any_accepted','route_opportunity_windows'),
    'safer_move_at_first_safer_opportunity':('route_first_safer_accepted','route_opportunity_windows'),
    'success_after_first_move_displaced':('success_first_move_displaced','eligible_first_move_displaced'),
    'success_per_move':('successful_windows','move_windows'),
    'success_per_invocation':('successful_windows','invocations'),
    'success_per_eligible':('successful_windows','eligible_windows'),
    'move_per_invocation':('move_windows','invocations'),
    'eligible_per_move':('eligible_windows','move_windows'),
    'first_bound_per_eligible':('first_eligible_bound_attack','eligible_windows'),
    'first_stop_per_eligible':('first_eligible_stop','eligible_windows'),
    'health_loss_per_owned_step':('hp_loss_sum','active_owner_steps')
}


def counts(audit, plan, kind, fields):
    result = np.zeros((audit['unique_scenarios'],2))
    for seed in actor_seeds(kind):
        games = audit['episodes'][f'{plan}_{kind}_{seed}']
        for i,row in enumerate(games):
            result[i] += [row['counts'].get(f,0) for f in fields]
    return result


def ratio(arr):
    out = np.full(arr.shape[:-1], np.nan)
    return np.divide(arr[...,0],arr[...,1],out=out,where=arr[...,1]>0)


def explore(split):
    source=HERE/f'{split}_audit.json'
    audit=read(source)
    n=audit['unique_scenarios']
    index=np.random.default_rng(981117).integers(0,n,(20000,n))
    report={'split':split,'scenarios':n,'replicates':len(index),'source_sha256':sha(source),
            'unit':'One sampled scene retains all three matched training seeds and both arms. Ratios pool counts. Post-treatment exposure and fixed actor seeds restrict interpretation. Missing denominator yields null and is excluded from the bootstrap interval. These are descriptive intervals without multiple comparison adjustment.',
            'metrics':{}}
    for plan in PLANS:
        for metric,fields in METRICS.items():
            by_arm={k:counts(audit,plan,k,fields) for k in KINDS}
            r={}
            for base in ('control','parent'):
                lhs,rhs=by_arm['revised'],by_arm[base]
                delta=ratio(lhs.sum(0))-ratio(rhs.sum(0))
                draws=ratio(lhs[index].sum(1))-ratio(rhs[index].sum(1))
                valid=draws[np.isfinite(draws)]
                r['revised_minus_'+base]=dict(counts_revised=lhs.sum(0).tolist(),counts_comparison=rhs.sum(0).tolist(),difference=float(delta) if np.isfinite(delta) else None,
                    valid_replicates=len(valid),percentile_95=np.quantile(valid,[.025,.975]).tolist() if len(valid) else None)
            report['metrics'][plan+'_'+metric]=r
    write(HERE/f'{split}_rates.json',report)


if __name__=='__main__':
    explore(sys.argv[1])
