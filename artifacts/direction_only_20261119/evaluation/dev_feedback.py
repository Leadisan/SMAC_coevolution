"""Select distinct development counterexamples for a subsequent model prompt."""
from collections import Counter, defaultdict
import sys
from layout import read, run, write


def main(round_id):
    p=run(round_id); raw=read(p/'development_raw.json'); stat=read(p/'development_results.json'); examples=defaultdict(dict);counts=Counter()
    for a, divergences in raw['first_differences'].items():
        if not a.startswith('revised'):continue
        for scene,diff in divergences.items():
            x,y=diff['base'],diff['candidate']; assert len(x['lower'])>=2 and x['action'] in x['lower'] and y['action'] in x['lower']
            category=('corrected' if y['joint'] and not x['joint'] else 'forgotten' if x['joint'] and not y['joint'] else 'kept_joint' if x['joint'] else 'both_failed')
            counts[category]+=1
            key=f"D{scene}t{diff['step']}a{x['action']}-{y['action']}"
            if key not in examples[category]:
                def packed(w):
                    return {k:w[k] for k in ('action','observed_coverage','actual','had_return','explicit','joint','hp_four','loss','dead','end_reason')}
                examples[category][key]=dict(id=key,arms=[],owner=x['owner'],target=x['target'],lower=x['lower'],start=x['start_coverage'],projected=x['predicted'],margins=x['margin'],hp0=x['hp_start'],strong=packed(x),learned=packed(y),scene_hash=diff['before'])
            examples[category][key]['arms'].append(a)
    selected={k:list(v.values())[:3] for k,v in sorted(examples.items())}
    path=p/'development_examples.json';write(path,dict(scope='Reusable development only. A different seed may reproduce the same action branch; each sample id appears once per category. Raw outcomes on common state and policies after this action, not evidence of a gain on unseen scenarios.',round=int(round_id),counts_over_scene_seed_first_divergences=dict(counts),examples=selected,totals={k:{'joint':v['total']['joint'],'opps':v['total']['opps'],'actual':v['total']['actual'],'n_wins':v['wins']} for k,v in stat['cards'].items()}))
    print('development examples',dict(counts))

if __name__=='__main__': main(*sys.argv[1:])
