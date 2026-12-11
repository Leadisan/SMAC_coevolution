"""Summarize frozen final games after all 600 games have completed; read-only training boundary."""
from pathlib import Path
from collections import Counter
import hashlib,json,math
from compare import HERE,audit,native,read
from statistics import median
codes={73:'狂热者',74:'追猎者',4:'巨像'}
def describe(r,arm,outcome):
    e,t,p=native(r['split'],arm,r['i'])
    initial=t[0];end=t[-1];first_death=next((f['step'] for f in t if len(f['allies'])<5),None)
    last_duel=next((f for f in t if len(f['allies'])==1 and len(f['visible_enemies'])==1),None)
    duel=None
    if last_duel:
        a=next(iter(last_duel['allies'].values()));b=next(iter(last_duel['visible_enemies'].values()))
        duel=dict(step=last_duel['step'],actor=codes[a[0]],visible_foe=codes[b[0]],own_hp_shield=sum(a[2:4]),visible_foe_hp_shield=sum(b[2:4]))
    first=r['first'];delta=None
    if first:
        delta=dict(step=first['step'],orders=[dict(actor=f'u{i}',type=codes[first['allies'][f'u{i}'][0]],old=a,new=b) for i,(a,b) in enumerate(zip(first['old'],first['new'])) if a!=b])
    return dict(stage=r['split'],scene=r['i'],seed=r['seed'],outcome=outcome,
        old=r['base'],candidate=r['new'],dead_allies=e['info']['dead_allies'],dead_enemies=e['info']['dead_enemies'],
        final_steps=e['steps'],opening_roster=dict(Counter(codes[v[0]] for v in initial['allies'].values())),
        first_confirmed_ally_loss=first_death,one_ally_one_visible_enemy=duel,
        first_command_change=delta,last_preterminal_allies=end['allies'],last_preterminal_visible=end['visible_enemies'],
        replay=str((p/'episode.SC2Replay').relative_to(HERE)),public_trace=str((p/'trace.jsonl.gz').relative_to(HERE)))
def seal():
    stages=['test1','test2','test3'];a='giant_cover_switch';b='forward_model';out=HERE/'reports'
    for s in stages:
        assert len(list((HERE/'games'/s/a).glob('*/complete.json')))==100
        assert len(list((HERE/'games'/s/b).glob('*/complete.json')))==100
    combined=audit(stages,a,b);rows=combined['rows']
    (out/'test1_forward_model.json').write_text(json.dumps(combined,indent=1))
    fail={}
    for arm,col in ((a,'base'),(b,'new')):
        nonwin=[describe(r,arm,r[col]) for r in rows if r[col]!='win']
        fail[arm]=dict(fail=len(nonwin),enemy_kills=dict(Counter(r['dead_enemies'] for r in nonwin)),
            terminal_outcomes=dict(Counter(r['outcome'] for r in nonwin)),
            first_visible_duels=sum(r['one_ally_one_visible_enemy'] is not None for r in nonwin),rows=nonwin)
    summary={k:combined[k] for k in ('total','splits')}
    g=summary['total']['gains'];l=summary['total']['lost'];n=g+l
    summary['paired_sign_p']=min(1.,2*sum(math.comb(n,i) for i in range(min(l,g)+1))/2**n) if n else 1.
    summary['requested_absolute']=285;summary['accepted']=summary['total']['newwins']>=285
    summary['failure_diagnostics']={a:{k:v for k,v in ds.items() if k!='rows'} for a,ds in fail.items()}
    summary['not_train_data']=True
    (out/'official_round2_failures.json').write_text(json.dumps(fail,ensure_ascii=False,indent=1))
    (out/'official_round2.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':seal()
