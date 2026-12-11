"""Find a second development opportunity with two genuinely reachable candidate leads and two targets."""
from pathlib import Path
from itertools import combinations
from inspect_pairs import entire
from runner import HERE,OLD,BASE,native
from features import gap,nearby,hp
cases=[]
for i in range(1,97):
    base,trace,path=entire(OLD,'learn',BASE,i,True)
    if i==10:continue
    for j,r in enumerate(trace):
        if j==0:continue
        us=r['allies'];foes=r['visible_enemies'];old=r['actions'];prev=trace[j-1]['allies']
        for a,b in combinations(us,2):
            aa,bb=old[int(a[1:])],old[int(b[1:])]
            if min(aa,bb)<6 or aa==bb:continue
            e,f=f'e{aa-6}',f'e{bb-6}'
            if any(z not in foes for z in [e,f]):continue
            if any(gap(us[front],foes[target])>.001 or not r['masks'][int(front[1:])][6+int(target[1:])] for front in [a,b] for target in [e,f]):continue
            if any(nearby(r,front)==0 or (nearby(r,front)==1 and hp(prev[front])-hp(us[front])<5) for front in [a,b]):continue
            for helper,w in us.items():
                if helper in [a,b] or w[0]==73 or w[4]>24:continue
                if w[4]<=8 and any(gap(w,x)<=0 for x in foes.values()):continue
                if not all(.05<gap(w,foes[target])<=3.6 for target in [e,f]):continue
                cases.append(dict(i=i,seed=base['sc2_seed'],step=j+1,fronts=[a,b],targets=[e,f],helper=helper,mask_success=True))
        if cases and cases[0]['i']==i:break
    if cases:break
first=dict(i=10,seed=272300009,step=6,fronts=['u3','u1'],targets=['e1','e2'],helper='u4',mask_success=False)
native.write(HERE/'binding_cases.json',[first,*cases[:1]])
print(first,cases[:1])
