"""Compare learned whole-case risk threshold and unconditional alternative in fresh development conditions."""
from audit_results import compare
from summary import rows, P, gettrace
import json

def case_ids(st):
    m=json.loads((P/'panels'/f'{st}.json').read_text())['episodes']
    return [i for i,e in enumerate(m,1) if 'medivac' in e['episode_config']['team_gen']['ally_team']]

def main(st):
    ids=case_ids(st);base=rows(st,'support_shot'); assert len(base)==96
    out={'stage':st,'n':96,'eligible':len(ids),'non_medical_unchanged_by_construction':96-len(ids),'base_total':sum(r['outcome']=='win' for r in base.values()),'arms':{}}
    for a in ['join_line','enroll_risk1','crossfire']:
        matched=compare(st,a,'support_shot',ids);s=matched['stats']['all'];other=out['base_total']-s['base_wins'];out['arms'][a]={'medical':s,'full_wins':other+s['new_wins']}
    d=compare(st,'enroll_risk1','crossfire',ids);out['gated_vs_ungated']=d['stats']['all']
    accept=keep=never=0;examples=[]
    for i in ids:
        tr=gettrace(st,'enroll_risk1',i); mode=next((r for r in tr if r['mode'].startswith('risk_')),None)
        if not mode:never+=1;continue
        if mode['mode'].startswith('risk_keep_'):keep+=1
        else:accept+=1
        examples.append(dict(i=i,step=mode['step'],pick=mode['mode']))
    out['deployment']=dict(adopt=accept,keep=keep,same_throughout=never,decisions=examples)
    x=out['arms'];out['paragraph']=f"{st} 的 96 个新标准开局中（其中 {len(ids)} 个有医疗机），第一轮部署 {out['base_total']} 胜、同伴开火后再加入火线 {x['join_line']['full_wins']} 胜、胜算门控后改共同射程 {x['enroll_risk1']['full_wins']} 胜、不加胜算门控的共同射程 {x['crossfire']['full_wins']} 胜。后两者只在含医疗机开局比较；其余场景按启动分支恒等。门控真实启动 {accept} 局，保留首轮 {keep} 局，全程同动作 {never} 局。"
    f='R4_late_validation.json' if st=='R4' else 'R3_risk_validation.json';(P/f).write_text(json.dumps(out,indent=2));print(out['paragraph'])
if __name__=='__main__':
    import sys
    main(sys.argv[1])
