"""Human-readable index and independent measurements of the executed plans."""
from score4 import *
from collections import Counter
def ledger():
    calls=[]
    rows=[]
    genes=[]
    tasks=['open1','open2','open3','open4','full2','full3','full4','late4']
    md=['# 上层输入、输出和训练回执','',
    '每一格链接到通过校验的原始输入、完整程序和请求记录。open 的四轮提案都只看基座训练。full 共享 open 的第一轮。late 共享 open 的前三轮。单位为条新增技能、条修改记录。','']
    count=Counter()
    for s in SEEDS:
        d=root(s)
        md.extend([f'## 团队 {s}　训练配置 {profile(s):03b}','','| 决策 | 原始文件 | 新增 | 修改 | 该轮后开发成功局 / 1024 |','|---|---|---:|---:|---:|'])
        for k in tasks:
            if not (d/'plans'/(k+'.json')).exists():continue
            plan=load(d/'plans'/(k+'.json'))
            receipt=load(d/'calls'/k/'accepted.json')
            path=f"{s}/calls/{k}/{receipt['attempt']}"
            dev=load(d/(k+'.json'))['dev']['wins'] if (d/(k+'.json')).exists() else '—'
            md.append(f"| {k} | [输入]({path}/prompt.txt) · [输出]({s}/plans/{k}.json) · [回执]({path}/result.json) | {len(plan['invent'])} | {len(plan['revise'])} | {dev} |")
            calls.append(receipt['receipt'])
            count[k]+=1
        md.append('')
        for arm in ARMS:
            for r in range(1,5):
                k=key(arm,r)
                prev=key(arm,r-1)
                if not (d/(k+'.json')).exists():continue
                q=load(d/(k+'.json'))
                old=load(d/(prev+'.json'))['bank']
                bank=q['bank']
                change=sum(x['gate']!=y['gate']for x,y in zip(old,bank))
                paid=sum(x['reward']!=y['reward']for x,y in zip(old,bank))
                nonzero=int((np.array(q['skill_change'][dim(old):])>0).sum())
                usage=np.array(q['dev']['usage'])
                rows.append(dict(seed=s,profile=profile(s),arm=arm,round=r,checkpoint=k,skills=len(bank),features=dim(bank),new=len(bank)-len(old),revised=len(q['plan']['revise']),gates_changed=change,rewards_changed=paid,new_features=dim(bank)-dim(old),new_heads_updated=nonzero,dev_wins=q['dev']['wins']))
                start=0
                for i,v in enumerate(bank):
                    end=start+len(v['features'])
                    genes.append(dict(seed=s,arm=arm,round=r,name=v['name'],purpose=v['purpose'],new=int(i>=len(old)),
                        changed_gate=int(i<len(old)and old[i]['gate']!=v['gate']),features=end-start,head_l2=float(np.linalg.norm(q['skill_change'][start:end])),
                        active=int(usage[i,0]),distinct=int(usage[i,1]),hits=int(usage[i,2])))
                    start=end
    (W/'DECISIONS.md').write_text('\n'.join(md))
    write('programs.csv',rows)
    if genes:write('skills.csv',genes)
    meta=dict(accepted=len(calls),tried=len(list(W.glob('24*/calls/*/try_*/request.json'))),by_stage=dict(count),
         model=sorted(set(q['model_requested']for q in calls)),reported=sorted(set(str(q['model_reported']) for q in calls)),
         effort=sorted(set(q['effort']for q in calls)),median_seconds=float(np.median([q['elapsed_seconds']for q in calls])),
         input_tokens=sum(q['usage']['input_tokens']for q in calls),output_tokens=sum(q['usage']['output_tokens']for q in calls))
    print(meta)
    save_json(W/'requests.json',meta)
if __name__=='__main__':ledger()
