"""Read only completed development receipts, never the blind panels or unreleased plans."""
from pathlib import Path
from collections import Counter
import json
import hashlib

HERE=Path(__file__).resolve().parent
X=HERE.parents[1]/'runs/bicoskill_v10_1m_s3100'
def read(p):return json.loads(p.read_text())
def rows(tag):
    assert '_dev_' in tag
    z=X/'jobs'/tag
    assert read(z/'job.json')['kind']=='dev' and read(z/'ok.json')['sha']==hashlib.sha256((z/'result.json').read_bytes()).hexdigest()
    data=read(z/'result.json')
    assert len(data['episodes'])==192 and data['wins']==sum(e['won'] for e in data['episodes'])
    return data['episodes']
def pairs(a,b):
    for x,y in zip(a,b,strict=True):
        assert all(x[k]==y[k] for k in ('case_id','seed','initial_state_hash')) and x['strict_restart'] and y['strict_restart']
        yield x,y
def tel(x):return x['planner_telemetry']
def dif(c,x,y):
    c['n']+=1
    c['saved']+=int(x['won']>y['won'])
    c['lost']+=int(x['won']<y['won'])
    c['net']+=x['won']-y['won']
def compare_shift(arm,d,i,k,task):
    earlier=read(d/f'{arm}_plan{i}.json')
    assert earlier['history']['adopted'] and not earlier['history']['used_parent_instead']
    a,b=[rows(earlier['confirm'][p]) for p in ['candidate','parent']]
    c=Counter()
    def eligible(x):return tel(x)['opening_cell'] in task['cells'] and task['event'] in tel(x)['opportunities']
    for x,y in pairs(a,b):
        c['all']+=1
        c['either']+=int(eligible(x) or eligible(y))
        c['new_total']+=int(eligible(x))
        c['parent_total']+=int(eligible(y))
        c['created']+=int(eligible(x) and not eligible(y))
        c['removed']+=int(eligible(y) and not eligible(x))
        if k not in tel(x)['windows']:continue
        c['old_skill_fired']+=1
        c['altered']+=int(tel(x)['actions_sha256']!=tel(y)['actions_sha256'])
        c['same_opportunity']+=int(eligible(x) and eligible(y))
        c['same_opportunity_timing_different']+=int(eligible(x) and eligible(y) and
            tel(x)['opportunities'][task['event']]!=tel(y)['opportunities'][task['event']])
    return c

def diagnostic():
    domains={}
    trial1={}
    chains={}
    flow={}
    summary={}
    for d in sorted(X.glob('seeds/s*/decisions')):
        s=d.parent.name
        def q(name):return read(d/(name+'.json'))
        base=rows(q('initial')['eval'])
        best=base
        for i in (1,2):
            k=f'r{i}'
            dec=q('full_plan'+str(i))
            h=dec['history']
            m=q(f'full_{k}_card')
            c=m['card']
            task=m['task']
            if i==1:
                probe=m['cost']['probes']
                for a,b in pairs(rows(probe[c['chosen']]),rows(probe['parent'])):
                    domain=('wide_giant' if tel(a)['giant'] else 'wide_no_giant') if tel(a)['wide'] else 'tight'
                    q1=trial1.setdefault(domain,Counter())
                    dif(q1,a,b)
                    for who,v in [('learned',a),('parent',b)]:
                        q1[who+'_won']+=v['won']
                        for name in ['edge_opportunities','edge_stop']:
                            q1[who+'_'+name]+=tel(v)['executed_commands'][name]
                        q1[who+'_activated']+=int('r1' in tel(v)['windows'])
            r=summary.setdefault(k,Counter())
            r['tasks']+=1
            r['admitted']+=int(c['admitted'])
            r['adopted']+=int(h['adopted'])
            r['actually_used_new']+=int(h['assignments'][k]>0)
            r['unit_hits']+=c['unit']['n']
            r['unit_changed']+=c['unit']['changed']
            r['unit_saved']+=c['unit']['saved']
            r['unit_lost']+=c['unit']['lost']
            r['same_roles_trial_net']+=c['vs_parent']['net']
            r['vs_incumbent_trial_net']+=c['vs_active']['net']
            r['positive_in_trial']+=int(c['vs_parent']['net']>0)
            r['replacement_control_within_one_game']+=int(abs(c['vs_parent']['net'])<=1)
            r['confirmation_net_of_adoptions']+=h['confirmation']['net'] if h['adopted'] else 0
            if h['adopted']:
                best=rows(dec['control'] if h['used_parent_instead'] else dec['screen'][dec['best']])
            if h['assignments'][k]>0:
                other=f'r{i+1}'
                nexttask=q(other+'_feedback')['task']
                tr=q('full_'+other+'_job')['training']
                assert tr['lib'][other]['task']==nexttask
                train=read(X/'jobs'/tr['tag']/'result.json')['stats']
                name=s+'_'+k+'_'+other
                sh=compare_shift('full',d,i,k,nexttask)
                group={}
                for label in ['early','late']:
                    if not (d/f'full_{other}_card.json').exists():break
                    pr=q(f'full_{other}_card')['cost']['probes']
                    a,b=[rows(pr[p]) for p in [label,'parent']]
                    stats={t:Counter() for t in ('all','both','old_then_new','new_only','new_then_old','old_only','neither')}
                    for x,y in pairs(a,b):
                        dif(stats['all'],x,y)
                        w=tel(x)['windows']
                        wx,wy=w.get(k),w.get(other)
                        if wx and wy:
                            dif(stats['both'],x,y)
                            cat='old_then_new' if wx['t']<wy['t'] else 'new_then_old'
                        else:cat='old_only' if wx else ('new_only' if wy else 'neither')
                        dif(stats[cat],x,y)
                    group[label]=stats
                chains[name]=dict(old=task['event'],new=nexttask['event'],prior_agent_steps=train['retained_'+k],shift=sh,trial=group,chosen=(q(f'full_{other}_card')['card']['chosen'] if group else None))
            flow[s+'_'+k]=dict(task=task['event'],target=task['target'],main=task['lead_guide'],helpers=task['partners'],
               unit=c['unit']['n'],changed=c['unit']['changed'],task_score_delta=c['unit']['means']['score'],
               admitted=c['admitted'],trial_net=c['vs_parent']['net'],plan=h['adopted'],in_play=h['assignments'][k],
               confirmation=h['confirmation']['net'],confirmation_same_roles=h['vs_same_roles']['net'])
        for x,y in pairs(best,base):
            u,v=tel(x),tel(y)
            assert (u['wide'],u['giant'])==(v['wide'],v['giant'])
            for name in ('all','wide' if v['wide'] else 'tight','giant' if v['giant'] else 'no_giant',
                      ('wide' if v['wide'] else 'tight')+('_giant' if v['giant'] else '_no_giant')):
                b=domains.setdefault(name,Counter())
                dif(b,x,y)
                b['base']+=y['won'];b['after_r2']+=x['won']
                b['new_used']+=int(any(u['skill_step_counts'].get(j) for j in ['r1','r2']))
                b['base_edge_stop']+=v['executed_commands']['edge_stop']
                b['base_edge_opportunities']+=v['executed_commands']['edge_opportunities']
    return dict(development='explore_192 and each adopted confirmation only, no independent tests',domains=domains,first_probe=trial1,chains=chains,flow=flow,summary=summary)
if __name__=='__main__':
    r=diagnostic()
    print(json.dumps({k:v for k,v in r.items() if k!='flow'},ensure_ascii=False))
    (HERE/'dev_feedback.json').write_text(json.dumps(r,indent=2,ensure_ascii=False)+'\n')
