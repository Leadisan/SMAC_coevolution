"""Inspect the V9 full-arm training exposures and paired local checks. No test data for tuning."""
import json
from pathlib import Path
from collections import Counter
OUT=Path(__file__).resolve().parent
V9=OUT.parents[1]/'runs/bicoskill_v9_1m_s2100'
def load(p):return json.loads(p.read_text())
def audit():
    data=[]
    for seed in (2100,2200,2300):
        base=V9 if seed==2100 else V9/f'replicas/s{seed}'
        for i in (1,2,3):
            sid=f'new_{i}'
            job=f's{seed}_'+('shared' if i==1 else 'full')+f'_r{i}'
            evidence=load(base/f'decisions/full_r{i}_evidence.json')['paired_evidence'][sid]
            req=load(base/f'decisions/full_r{i}_request.json')['task']
            row=dict(seed=seed,round=i,name=req['skill_name'],arch=req['behavior_archetype'])
            for phase in ('explore','joint'):
                rec=load(V9/'jobs'/(job+'_'+phase)/'result.json')
                row[phase]=dict(steps=rec['total_native_steps'],trained=rec['trainable_agent_steps_total'],
                   new=rec['skill_steps_total'][sid],live=rec['alive_agent_steps'],kills=rec['confirmed_kills_total'],
                   unknown=rec['unknown_disappears_total'])
            row.update(unit=evidence['local_check'],gain_vs_parent=evidence['learned_slot']['paired_vs_reference'],
                       gain_vs_active=evidence['joint_deployment']['paired_vs_reference'])
            def read(label):return load(V9/'jobs'/(job+'_'+label)/'result.json')['episodes']
            a=read('unit_'+sid+'_new')
            b=read('unit_'+sid+'_parent')
            c=Counter()
            for e,f in zip(a,b,strict=True):
                assert e['case_id']==f['case_id'] and e['initial_state_hash']==f['initial_state_hash']
                t=e['planner_telemetry']; u=t['local']; v=f['planner_telemetry']['local']
                if not u:continue
                assert u['entry']==v['entry']
                c['local_diff']+=int(u['success']!=v['success'])
                c['steps']+=t['skill_step_counts'][sid]
                c['under8_agent_steps']+=int(t['skill_step_counts'][sid]<8)
                c['both_pass']+=int(u['success'] and v['success'])
                c['both_fail']+=int(not u['success'] and not v['success'])
                c['local_pass_team_net']+=u['success']*(e['won']-f['won'])
                c['local_improved_team_net']+=int(u['success'] and not v['success'])*(e['won']-f['won'])
                c['hit']+=1
            row['window']=dict(c)
            data.append(row)
    (OUT/'v9_training_diagnosis.json').write_text(json.dumps(data,indent=2)+'\n')
    for x in data:
        u=x['unit'];e=x['explore'];j=x['joint']
        print(x['seed'],x['name'],'new samples',e['new'],j['new'],round(100*j['new']/j['trained'],2),'%','local',u['success'],u['parent_success'],u['eligible'],'diff/window',x['window']['local_diff'],x['window']['under8_agent_steps'],'deploy/parent',x['gain_vs_active']['net'],x['gain_vs_parent']['net'])
    for k in ['explore','joint']:
        a=sum((Counter(x[k]) for x in data),Counter())
        print(k,a, a['new']/a['live'])
    for keep in (True,False):
        rows=[x for x in data if x['unit']['admitted']==keep]
        print('admit',keep,sum((Counter(x['unit']) for x in rows),Counter()),sum((Counter(x['window']) for x in rows),Counter()))
if __name__=='__main__':audit()
