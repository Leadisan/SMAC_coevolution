"""Audit the pre-existing results separately. Keep retrospective scores out of the prospective test."""
from audit import D,read,sha,check_equal_inputs,summary,allowed,validate_panel,t,won,f
import json
R=D.parent/'bicoskill_v62_coev_s1720'
P=D.parent/'bicoskill_v62_p0_s1710'
res={}
for phase in ('explore','confirm'):
    panel=validate_panel(read(P/'panels'/f'p0_dev_{phase}_150.json'))
    d={k:read(P/'evals'/f'{phase}_150_{k}.json') for k in ['AB','RALLY_TEAM_DV_AB','BB']}
    check_equal_inputs(d,panel)
    a,c,b=[e['episodes'] for e in d.values()]
    ids=[j for j,e in enumerate(a) if allowed(e)]
    res['development_'+phase]=summary({'AB':[a[i] for i in ids],'Rally_AB':[c[i] for i in ids],'BB':[b[i] for i in ids]})
r_panel=validate_panel(read(R/'panels'/'r2_confirm_150.json'))
cross={p.stem:read(p) for p in (R/'confirm2_evals').glob('*.json')}
check_equal_inputs(cross,r_panel)
res['cross_confirm']=summary({k:v['episodes'] for k,v in cross.items()})
lock=read(R/'test_lock.json')
panel=validate_panel(read(R/'panels/blind_300.json'))
assert lock['panels']['blind_300']==panel['sha256']
d={p.stem:read(p) for p in (R/'blind/blind_300').glob('*.json') if p.stem in lock['plans']}
check_equal_inputs(d,panel)
for val in d.values():assert val['lock_sha256']==sha(R/'test_lock.json')
e={k:v['episodes'] for k,v in d.items()}
res['blind300']=summary(e)
res['blind300_by_opening']={key:summary({k:[v for v in rows if f(v)['cell']==key] for k,rows in e.items()})
                         for key in sorted(set(f(v)['cell'] for v in e['backbone_base']))}
if 'p1_fixed_rally_ab' in d:
    # Sensitivity only. Other methods on this test were available when designing the rule.
    a=e['p1_fixed_ab']
    c=e['p1_fixed_rally_ab']
    g=e['gen_eq_p3']
    res['retrospective300']=summary({'adaptive':[y if allowed(x) else x for x,y in zip(a,c)],
        'Rally_or_GEN':[y if allowed(x) else x for x,y in zip(g,c)],'GEN':g,'fixed_AB':a,'fixed_Rally_AB':c})
(D/'background.json').write_text(json.dumps(res,indent=2,sort_keys=True)+'\n')
for k,v in res.items():
    if 'wins' in v:print(k,v['wins'])

if 'p1_fixed_rally_ab' in e:
    a=e['p1_fixed_ab']
    c=e['p1_fixed_rally_ab']
    res['spread_rally_by_enemy_visible']={}
    for vis in [False,True]:
        idx=[i for i,ep in enumerate(a) if f(ep)['cell']=='spread_balanced' and f(ep)['enemy_visible_t0']==vis]
        res['spread_rally_by_enemy_visible'][str(vis)]=summary({'AB':[a[i] for i in idx],'Rally_AB':[c[i] for i in idx]})
    res['union_of_BB_AB_RallyAB_FULL']=sum(any(won(row) for row in rows) for rows in zip(a,c,e['backbone_base'],e['bicoskill_v62_full']))
    (D/'background.json').write_text(json.dumps(res,indent=2,sort_keys=True)+'\n')
