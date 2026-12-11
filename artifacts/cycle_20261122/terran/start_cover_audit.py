"""Reconstruct and test the single decision over two recorded, matched native whole-game trajectories."""
import json,sys
from summary import P,rows,gettrace
from audit_results import compare
from collections import Counter

def choose(st,i,arm,ctrl):
    x=gettrace(st,ctrl,i);y=gettrace(st,arm,i)
    for left,right in zip(x,y):
        assert left['allies']==right['allies'] and left['enemies']==right['enemies'] and left['masks']==right['masks']
        if left['actions']==right['actions']:continue
        assert right['mode'].startswith('first_contact_cover_'),right['mode']
        a=right['mode'].removeprefix('first_contact_cover_');u=left['allies'][a];mask=left['masks'][int(a[1:])];legal=any(v[0]!=54 and mask[6+int(e[1:])] for e,v in left['enemies'].items()); keep=u[3]<=8 and legal
        return (ctrl if keep else arm),{'step':left['step'],'actor':a,'cd':u[3],'legal':bool(legal),'keep':bool(keep)}
    assert len(x)==len(y)
    return ctrl,None

def audit(st):
    episodes=json.loads((P/'panels'/f'{st}.json').read_text())['episodes'];measure={};info=[]
    variants={a:rows(st,a) for a in ['first_contact','medical_contact','join_line','support_shot','champ','start_cover']};
    for i,e in enumerate(episodes,1):
        med='medivac' in e['episode_config']['team_gen']['ally_team'];arm='medical_contact' if med else 'first_contact';base='join_line' if med else ('support_shot' if st=='R4' else 'champ')
        if i not in variants[arm] or i not in variants[base]:continue
        selected,point=choose(st,i,arm,base); old=variants[base][i]['outcome']=='win';new=variants[selected][i]['outcome']=='win'; uncond=variants[arm][i]['outcome']=='win'; 
        if i in variants['start_cover']:
            ref=gettrace(st,selected,i);actual=gettrace(st,'start_cover',i);assert [(r['actions'],r['allies'],r['enemies'],r['masks']) for r in ref]==[(r['actions'],r['allies'],r['enemies'],r['masks']) for r in actual] and new==(variants['start_cover'][i]['outcome']=='win')
        info.append(dict(i=i,seed=e['sc2_seed'],medical=med,decision=point,source=selected,control_won=old,ungated_won=uncond,new_won=new,native_audited=i in variants['start_cover']))
    for name,ls in [('all',info),('untouched_R5_after16',[r for r in info if st=='R5' and r['i']>16])]:
        measure[name]=dict(n=len(ls),base=sum(r['control_won'] for r in ls),full_skill=sum(r['ungated_won'] for r in ls),start=sum(r['new_won'] for r in ls),gain=sum(r['new_won'] and not r['control_won'] for r in ls),lost=sum(r['control_won'] and not r['new_won'] for r in ls),accepted=sum(r['decision'] is not None and not r['decision']['keep'] for r in ls),actual_audits=sum(r['native_audited'] for r in ls))
    p=P/f'{st}_start_cover_current.json';p.write_text(json.dumps({'stage':st,'expected_n':len(episodes),'stats':measure,'rows':info},indent=2));print(st,measure['all'],measure['untouched_R5_after16'])

if __name__=='__main__':
    for st in ['R1','R3','R4','R5']:audit(st)
