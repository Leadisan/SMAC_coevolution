"""An independently run fixed P1 comparison on second-triplet openings, with outcome release after P2."""
from formal import *
MAP={'holdA':'round2_reference_A','holdB':'round2_reference_B','holdC':'round2_reference_C'}
def prepare():
 first=native.read(HERE/'freeze_A.json');a=first['arm'];assert first['arm_sha']==native.sha(native.arm_path(a))
 for s,dest in MAP.items():native.write(native.manifest(dest),native.read(native.manifest(s)))
 native.write(HERE/'round2_previous_reference.json',dict(arm=a,arm_sha=first['arm_sha'],copies={s:{'dest':d,'sha':native.sha(native.manifest(d))} for s,d in MAP.items()},purpose='Additional reference on identical held-out openings to distinguish incremental improvement over round one from gains over the earlier baseline. No result until all held-out candidate games finish.'))
def release():
 lock=native.read(HERE/'round2_previous_reference.json');a=lock['arm'];z={};allrows=[]
 for s,d in MAP.items():
    c=native.read(HERE/f'freeze_{s}.json')['arm'];assert lock['copies'][s]['sha']==native.sha(native.manifest(s))==native.sha(native.manifest(d));rr=[]
    for i in range(1,101):
        one=fetch(d,a,i,True);two=fetch(s,c,i,True);assert one and two
        old,bt=one;new,nt=two;assert old['initial_state_sha256']==new['initial_state_sha256'] and old['sc2_seed']==new['sc2_seed'] and old['scenario_sha256']==new['scenario_sha256']
        first=None
        for j,(x,y) in enumerate(zip(bt,nt)):
            assert x['before']==y['before'] and x['masks']==y['masks']
            if x['actions']!=y['actions']:first=j+1;break
        if first is None:assert len(bt)==len(nt) and old['outcome']==new['outcome']
        rr.append(dict(i=i,seed=old['sc2_seed'],base=old['outcome'],candidate=new['outcome'],first_changed_decision=first))
    z[s]=aggregate(rr);allrows.extend(rr)
 out=dict(reference=a,new=c,per_panel=z,pooled=aggregate(allrows),pairs=allrows);native.write(HERE/'reports'/'holdA_round2_vs_round1.json',out);print(out['pooled'])
if __name__=='__main__':
 if sys.argv[1]=='prepare':prepare()
 elif sys.argv[1]=='run':
    a=native.read(HERE/'round2_previous_reference.json')['arm'];run([(s,a,i) for i in range(1,101) for s in MAP.values()],int(sys.argv[2]))
 elif sys.argv[1]=='release':release()
