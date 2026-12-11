"""Summarize paired evidence and outcomes without selecting any independent result."""
from collections import Counter
from direction_score import OUTCOMES
from reachable_pair import choose


def summarize_relative(cases,params):
    counts=Counter(); metrics=Counter(); scenes={}; details=[]
    for state in cases:
        strong=state['strong']
        choice,predictions=choose(params,state['features'],strong)
        realized=state['outcomes'][choice];baseline=state['outcomes'][strong]
        scene=scenes.setdefault(str(state['scene']),Counter())
        scene['states']+=1
        for name,a,b in zip(OUTCOMES,realized,baseline):
            metrics['selected_'+name]+=a; metrics['strong_'+name]+=b
            if name in ('joint','actual','loss','death'):scene[name+'_diff']+=a-b
        counts.update(changed=choice!=strong,fixes=realized[0]>baseline[0],regressions=realized[0]<baseline[0],
                      oracle_joint=max(v[0] for v in state['outcomes'].values()))
        details.append(dict(scene=state['scene'],step=state['step'],owner=state['owner'],target=state['target'],
                            strong=strong,choice=choice,predicted=predictions,observed=state['outcomes']))
    return dict(n=len(cases),n_scenes=len(scenes),**counts,**metrics,scenes=scenes),details
