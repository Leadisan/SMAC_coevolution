"""Prespecified runs only. Post hoc breakdown of development outcomes by roster."""
from dev_feedback import HERE,X,read,rows,tel,pairs,dif,Counter,json

def roster(team):
    assert len(team)==5 and set(team)<={'stalker','zealot','colossus'}
    return ''.join(str(team.count(u))+k for u,k in [('stalker','s'),('zealot','z'),('colossus','c')] if u in team)
def main():
    stats={}
    tasks={}
    unique={}
    for name in ('explore_192','confirm1_192'):
        cases=read(X/'panels'/(name+'.json'))['cases']
        unique[name]=[z['case_id'] for z in cases]
        for d in sorted(X.glob('seeds/s*/decisions')):
            s=d.parent.name
            def get(f):return read(d/(f+'.json'))
            tag=get('initial')['eval'] if name=='explore_192' else get('full_plan1')['confirm']['anchor']
            assert read(X/'jobs'/tag/'job.json')['plan']=={'layers':[],'background':[]}
            base=rows(tag)
            if name=='explore_192':
                inc=base
                for i in (1,2):
                    plan=get('full_plan'+str(i))
                    if plan['history']['adopted']:
                        inc=rows(plan['control'] if plan['history']['used_parent_instead'] else plan['screen'][plan['best']])
                probes=[]
                for i in [1,2,3]:
                    k=f'r{i}'
                    tr=get('full_'+k+'_job')['training']
                    t=tr['lib'][k]['task']
                    a=tasks.setdefault(k,{})
                    a[s]=dict(event=t['event'],cells=t['cells'],allows_2s3z=any(e.endswith('_melee') for e in t['cells']),
                              allows_3s2z=any(e.endswith('_balanced') for e in t['cells']))
                    c=get('full_'+k+'_card')
                    j=c['cost']['probes']
                    q=rows(j[c['card']['chosen']])
                    old=rows(j['parent'])
                    assert len(list(pairs(base,q)))==len(list(pairs(q,old)))==192
                    probes.append((k,q,old))
                assert len(list(pairs(inc,base)))==192
            for l,(e,ep) in enumerate(zip(cases,base,strict=True)):
                assert e['case_id']==ep['case_id']
                teams=e['reset_config']['team_gen']
                assert sorted(teams['ally_team'])==sorted(teams['enemy_team'])
                comp=roster(teams['ally_team'])
                grp=tel(ep)['opening_cell']
                if comp=='2s3z':assert grp.endswith('_melee')
                if comp=='3s2z':assert grp.endswith('_balanced')
                for layout in ['total',e['geometry']]:
                    r=stats.setdefault(comp,{}).setdefault(layout,Counter())
                    r['pairs']+=1
                    r['base']+=ep['won']
                    if name=='explore_192':
                        r['explore_n']+=1
                        r['explore_base']+=ep['won']
                        r['after2']+=inc[l]['won']
                        r['after2_active']+=int(any(tel(inc[l])['skill_step_counts'].get(k,0) for k in ('r1','r2')))
                        for k,q,old in probes:
                            hit=k in tel(q[l])['windows']
                            assert hit==(k in tel(old[l])['windows'])
                            if hit:
                                assert tel(q[l])['windows'][k]['entry']==tel(old[l])['windows'][k]['entry']
                            r[k+'_hit']+=int(hit)
                            r[k+'_diff']+=int(tel(q[l])['actions_sha256']!=tel(old[l])['actions_sha256'])
                            v=q[l]['won']-old[l]['won']
                            r[k+'_saved']+=int(v>0)
                            r[k+'_lost']+=int(v<0)
    assert len(set(sum(unique.values(),[])))==384
    assert sum(v['total']['base'] for v in stats.values())==887+895
    assert sum(v['total']['after2'] for v in stats.values())==899
    assert all(v['total']['pairs']%8==0 for v in stats.values())
    out=dict(baseline_panels=list(unique),probe_panel='explore_192',seeds=8,rosters=stats,tasks=tasks)
    (HERE/'rosters.json').write_text(json.dumps(out,indent=2)+'\n')
    for k,v in sorted(stats.items(),key=lambda p:-p[1]['total']['pairs']):
        if v['total']['pairs']<80:continue
        print(k,[(m,c['base'],c['pairs'],round(100*c['base']/c['pairs'],2)) for m,c in v.items()])
    for k in ('2s3z','3s2z'):print(k,stats[k]['total'])
    for k,v in tasks.items():print(k, sum(z['allows_2s3z'] for z in v.values()),sum(z['allows_3s2z'] for z in v.values()))
if __name__=='__main__':main()
