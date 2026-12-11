"""Exploratory cross-validated static routing from measured whole-episode outcomes.

This is an OFFLINE reassembly probe, not a fresh native run of a deployed router.
The only feature is public regime_4. No seed, enemy geometry or case ID enters it.
"""
import json
import numpy as np
from paper_coev.diagnostics.lower_learning_20261210 import OUT
from paper_coev.protocol import assert_paired, save_json
from paper_coev.vec_env import exact_mcnemar


def main():
    arms=['ppo_original','ppo_unsoftened','ppo_unsoftened_potential']
    result=[json.loads((OUT/'evals'/f'{a}_greedy.json').read_text()) for a in arms]
    for r in result[1:]:
        assert_paired(result[0],r)
    outcomes=np.array([r['outcomes'] for r in result],dtype=int)
    buckets=np.array([e['regime_4'] for e in result[0]['episodes']])
    rng=np.random.default_rng(610923)
    folds=np.full(outcomes.shape[1],-1,dtype=int)
    for bucket in sorted(set(buckets)):
        ix=np.flatnonzero(buckets==bucket);rng.shuffle(ix)
        folds[ix]=np.arange(len(ix))%4
    predictions=np.full(len(folds),-1,dtype=int)
    global_predictions=predictions.copy()
    choice=predictions.copy()
    detail=[]
    for fold in range(4):
        tr=np.flatnonzero(folds!=fold);te=np.flatnonzero(folds==fold)
        assert not set(tr)&set(te)
        global_rates=outcomes[:,tr].mean(axis=1)
        global_choice=int(global_rates.argmax())
        rules={}
        for bucket in sorted(set(buckets)):
            ids=tr[buckets[tr]==bucket]
            scores=(outcomes[:,ids].sum(axis=1)+4.*global_rates)/(len(ids)+4.)
            rules[str(bucket)]=dict(skill=arms[int(scores.argmax())],train_n=len(ids),scores=scores.tolist())
        for i in te:
            selected=arms.index(rules[str(buckets[i])]['skill'])
            choice[i]=selected
            predictions[i]=outcomes[selected,i]
            global_predictions[i]=outcomes[global_choice,i]
        detail.append(dict(fold=fold,train_indices=tr.tolist(),test_indices=te.tolist(),
                           global_choice=arms[global_choice],rules=rules))
    assert (predictions>=0).all() and (folds>=0).all()
    evidence=dict(scope='Exploratory offline 4-fold static-routing probe, NOT native router evaluation or final held-out evidence',
                  feature='public regime_4 only',fold_seed=610923,prior_pseudocount=4,
                  arms=arms,n=len(folds),fixed_original_wins=int(outcomes[0].sum()),
                  hindsight_best_fixed_wins=int(outcomes.sum(axis=1).max()),
                  hindsight_oracle_union_wins=int(outcomes.any(axis=0).sum()),
                  cross_validated_regime_router_wins=int(predictions.sum()),
                  cross_validated_global_selection_wins=int(global_predictions.sum()),
                  vs_fixed_original=exact_mcnemar(outcomes[0].tolist(),predictions.tolist()),
                  vs_fold_global=exact_mcnemar(global_predictions.tolist(),predictions.tolist()),
                  case_choices=[dict(case_id=result[0]['episodes'][i]['case_id'],fold=int(folds[i]),
                                     public_regime=str(buckets[i]),selected_skill=arms[choice[i]],
                                     outcome=int(predictions[i])) for i in range(len(folds))],fold_details=detail)
    save_json(OUT/'routing_probe.json',evidence)
    print({k:evidence[k] for k in ['n','fixed_original_wins','hindsight_oracle_union_wins',
                   'cross_validated_regime_router_wins','cross_validated_global_selection_wins','vs_fixed_original']})


if __name__=='__main__':
    main()
