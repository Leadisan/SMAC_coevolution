"""Read all four versions of each probe, including cases with shifted exposure."""
import json
from collections import Counter
from pathlib import Path
BASE=Path(__file__).resolve().parent
RAW=BASE/'before_joint'
JOBS=BASE.parents[1]/'runs'/'bicoskill_v9_1m_s2100'/'jobs'
def read(f):return json.loads(f.read_text())
def verify(group,r):
    files=list(Path(r['journal']).glob('worker_*.steps'))
    assert len(files)==16
    count=0
    for f in files:
        data=f.read_bytes()
        n=data.count(b'dev_eval ok\n')
        assert len(data)==n*12
        count+=n
    assert len(r['episodes'])==group and count==sum(r['steps'].values())==sum(e['ep_len'] for e in r['episodes'])
    assert all(e['strict_restart'] and e['won'] in (0,1) for e in r['episodes'])
    return count

def main():
    assert (RAW/'exit').read_text().strip()=='0'
    scores=read(RAW/'results.json')
    total=Counter()
    detail=[]
    for r,t in zip(scores,read(BASE/'v9_training_diagnosis.json'),strict=True):
        name=r['name']
        i=t['round']
        c=Counter()
        assert r['late']==t['unit']
        for label,n in [('unit',80),('exp',150)]:
            cols=[]
            for key in ([f'_unit_new_{i}_new',f'_unit_new_{i}_parent'] if label=='unit' else [f'_probe_new_{i}',f'_probe_new_{i}_parent']):
                new=read(RAW/(name+key)/'pre.json')
                old=read(JOBS/(name+key)/'result.json')
                c['episodes']+=n
                c['steps']+=verify(n,new)
                verify(n,old)
                assert new['program_sha']==old['program_sha']
                assert new['ckpt_sha']==read(JOBS/(name+'_explore')/'result.json')['final_sha']
                cols.extend([new['episodes'],old['episodes']])
            for a,b,x,y in zip(*cols,strict=True):
                assert len({(z['case_id'],z['seed'],z['initial_state_hash']) for z in (a,b,x,y)})==1
                if label=='unit':
                    a,b,x,y=[z['planner_telemetry']['local'] for z in (a,b,x,y)]
                    assert (a or {}).get('entry')==(x or {}).get('entry') and (b or {}).get('entry')==(y or {}).get('entry')
                    if a and b:
                        c['both_hit']+=1
                        c['same_entry']+=int(a['entry']==b['entry'])
                    c['only_early']+=int(bool(a) and not b)
                    c['only_late']+=int(bool(b) and not a)
                    continue
                for phase,v,u in [('early_slot',a,x),('late_slot',b,y),('trial_change',b,a),('parent_change',y,x)]:
                    d=v['won']-u['won']
                    c[phase+'_saved']+=int(d>0)
                    c[phase+'_lost']+=int(d<0)
                    c[phase+'_net']+=d
                    c[phase+'_changed']+=int(v['planner_telemetry']['actions_sha256']!=u['planner_telemetry']['actions_sha256'])
                e=a['won']-x['won']
                l=b['won']-y['won']
                c['early_saved_persist']+=int(e==l==1)
                c['early_lost_persist']+=int(e==l==-1)
                c['early_saved_to_lost']+=int(e==1 and l==-1)
                c['early_lost_to_saved']+=int(e==-1 and l==1)
        for k in ['early','late']:
            for item in ['eligible','success','parent_success','local_saved','local_lost','changed','admitted']:
                c[k+'_'+item]+=int(r[k][item])
        for key in ['early_slot','late_slot','trial_change','parent_change']:
            assert all(c[key+'_'+x]==r[key][x] for x in ('saved','lost','net'))
        assert c['late_slot_net']==c['early_slot_net']+c['trial_change_net']-c['parent_change_net']
        detail.append(dict(name=name,arch=t['arch'],**c))
        total.update(c)
    assert total['episodes']==4140
    (RAW/'audit.json').write_text(json.dumps(dict(total=total,detail=detail),indent=2)+'\n')
    print(total)
    for r in detail:
        print(r['name'],r['arch'],[r[k] for k in ['early_eligible','early_success','early_parent_success','early_slot_net','late_slot_net','trial_change_net','parent_change_net']])
if __name__=='__main__':main()
