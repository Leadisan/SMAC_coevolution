"""Retrospective check of the operational size of deployment edits on identical I rollouts."""
from coach import *
import csv

def run():
    records=[]
    for s in SEEDS:
        d=path(s)
        _,q=local(d,'Ifull')
        row=read(d/'I.json')
        tac=row['tactics'];lib=row['bank']
        base=signals(lib,*fields(q),tac)[0]
        old=center(base,q['av']).reshape(*q['av'].shape,-1)
        for p in 'FS':
            if not (d/(p+'.plan.json')).exists():continue
            x=read(d/(p+'.plan.json'))
            change=x['change'];nm=change['name'] if change else None
            new=signals(lib,*fields(q),redeploy(tac,change))[0]
            diff=np.max(abs(old-center(new,q['av']).reshape(old.shape)),axis=(2,3))>1e-5
            active=sorted(set(q['ep'][diff.any(1)].tolist()))
            rec=dict(seed=s,plan=p,changed=nm,first=nm in [a['name'] for a in read(d/'I.plan.json')['invent']],
                     affected=int(diff.sum()),episodes=len(active))
            records.append(rec)
    for p in 'FS':
        a=[r for r in records if r['plan']==p]
        print(p,len(a),sum(r['first'] for r in a),sum(r['affected']>0 for r in a),sum(r['episodes'] for r in a),sum(r['affected'] for r in a))
    if len(records)==36:
        with (Z/'deployment.csv').open('w',encoding='utf-8-sig')as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
if __name__=='__main__':run()
