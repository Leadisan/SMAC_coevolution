"""Read accepted planning evidence, verify each D pilot against complete native development rollouts."""
import json
from pathlib import Path
from collections import Counter
from hashlib import sha256
from statistics import mean
from concurrent.futures import ProcessPoolExecutor
from paper_coev.coev_v14.common import read, sha, DIR, STARTS
from paper_coev.coev_v14.evidence import pairs
from paper_coev.coev_v13.evidence import _task
from paper_coev.protocol import assert_paired
OUT=Path(__file__).resolve().parent
def load(s,arm):
    folder=DIR/f'calls/continue_deploy_s{s}_{arm}_2'
    r=read(folder/'accepted.json')
    p=folder/r['attempt']
    prompt=(p/'prompt.txt').read_text()
    assert sha256(prompt.encode()).hexdigest()==read(p/'result.json')['prompt_sha256']
    d=json.loads(prompt[prompt.index('{'):])
    chosen=r['answer']['choice']
    t=DIR/f'seeds/s{s}/decisions'
    expected=read(t/'after_opening.json')['menu'] if arm in 'CD' else read(t/'precommit.json')['2']
    assert d['proposals']==expected
    rows=[]
    for k in 'ab':
        task=d['proposals'][k]
        local=d['paired'][k]['local']
        job=d['stats'][k]
        q=d['paired'][k]['outcomes']['all']
        contact=d['practice'][k]
        practice=Counter()
        for line in contact['complete'].values():
            practice.update(dict(zip(contact['columns'],line,strict=True)))
        cases=local['at8']
        assert local['metric']==task['metric'] and q['n']==128 and job['steps']==32768
        assert q['net']==q['saved']-q['lost']
        rows.append(dict(s=s,arm=arm,k=k,chosen=k==chosen,name=task['name'],metric=task['metric'],
            task=task,stats=job,local=local,at8=cases,practice=dict(practice),ref=q['wins']-q['net'],**q))
    return rows
def checked(tag):
    assert '_dev_pilot2_128_' in tag
    p=DIR/'jobs'/tag
    assert read(p/'ok.json')['sha']==sha(p/'result.json')
    return read(p/'result.json')
def verify_d(s):
    rows=load(s,'D')
    jobs=[read(f) for f in (DIR/'jobs').glob(f's{s}_dev_pilot2_128_*/job.json')]
    old,=[j for j in jobs if {k['skill'] for k in j['plan']}=={'1'}]
    ref=checked(old['tag'])
    for r in rows:
        new,=[j for j in jobs if '2' in j['lib'] and j['lib']['2']['task']==r['task'] and j['plan']==[dict(m,skill='2') for m in r['task']['rules']]+old['plan']]
        j=checked(new['tag'])
        assert_paired(j,ref)
        cross=pairs(j,ref,skill='2',metric=r['metric'])
        assert cross['active_unit']==r['local']
        assert all(r[k]==cross['groups']['all'][k] for k in ('n','wins','saved','lost','net'))
        r.update(cases=[],ref_tag=old['tag'],tag=new['tag'])
        for i,(a,b) in enumerate(zip(j['episodes'],ref['episodes'],strict=True)):
            t=a['planner_telemetry']
            if '2' not in t['entries']:continue
            start=t['entries']['2']
            f,g=t['trace'],b['planner_telemetry']['trace']
            at=start+8
            if at>=min(len(f),len(g)):continue
            own=[z for z,x in enumerate(f[start]['roles']) if x=='2']
            other=[z for z in range(5) if f[start]['hp'][z]>0 and z not in own]
            delta,_=_task(r['metric'],f,g,start,at,own,other)
            if delta is None:continue
            born=lambda v,w:sum(v[at]['hp'][z] for z in w)
            changes=dict(hp=born(f,own)-born(g,own),others=born(f,other)-born(g,other),
              reach=f[at]['joint']-g[at]['joint'],delta=delta)
            outcome=''.join('W' if ep['won'] else 'L' for ep in (b,a))
            r['cases'].append(dict(i=i,t=start,own=own,out=outcome,**changes))
        if r['local']['ambiguous']==0:
            assert len(r['cases'])==r['at8']['n']
            assert sum(c['delta']>1e-6 for c in r['cases'])==r['at8']['better']
    return rows
def stats(rows):
    count=Counter()
    metrics=Counter()
    for r in rows:
        d=r['at8']['mean']
        l=r['local']
        pr=r.get('practice',{})
        count.update({k:r[k] for k in ('n','wins','lost','saved','net','ref')})
        count.update({k:l[k] for k in ('active','aligned_changed','changed_entry_command')})
        count.update({k:pr.get(k,0) for k in ('1_both','1_parallel','1_before','1_separate','1_into')})
        count.update(tasks=1,local_positive=int(d is not None and d>0),team_positive=int(r['net']>0),
          both_pos=int(d is not None and d>0 and r['net']>0),train_active=pr.get('active',0),
          local_measured=r['at8']['n'],local_better=r['at8']['better'],local_worse=r['at8']['worse'])
        metrics[r['metric']]+=1
    return dict(**count,metrics=dict(metrics))
def v13():
    q=[]
    for f in sorted((DIR.parent/'bicoskill_v13_1m_s6100'/'seeds').glob('s*/decisions/D_plan?.json')):
        a=read(f)['history']
        l=a['active']; u=a['unit']
        q.append(dict(s=f.parents[1].name,r=int(a['skill']),metric=l['metric'],local=l,at8=l['at8'],
                ref=u['wins']-u['net'],choice=a['choice'],confirmation=a['confirm'],**u))
    return q
if __name__=='__main__':
    result={}
    old=v13()
    result['historical_rows']=old
    for r in [2,3]:
        result[f'v13unit{r}']=stats([q for q in old if q['r']==r])
        print('v13',r,result[f'v13unit{r}'])
    ready=[s for s in STARTS if all((DIR/f'calls/continue_deploy_s{s}_{arm}_2/accepted.json').exists() for arm in 'ABCD')]
    with ProcessPoolExecutor(3) as pool: full=[z for rows in pool.map(verify_d,ready) for z in rows]
    result['ready']=ready
    print('ready',ready)
    for arm in 'ABCD':
        rows=full if arm=='D' else [z for s in ready for z in load(s,arm)]
        result['rows'+arm]=rows
        result[arm]=stats(rows)
        result[arm+'pick']=stats([x for x in rows if x['chosen']])
        print(arm,result[arm])
        print('pick',[(k,result[arm+'pick'][k]) for k in ['wins','ref','net','local_positive','team_positive']])
    for r in full:
        print(r['s'],r['k'],'*' if r['chosen'] else '-',r['metric'],r['at8']['mean'],r['net'],r['saved'],r['lost'],r['local']['active'],r['local']['aligned_changed'],r['at8']['d_joint'],r['at8']['d_other_hp'])
    (OUT/'pilot_read.json').write_text(json.dumps(result,indent=1,ensure_ascii=False))
