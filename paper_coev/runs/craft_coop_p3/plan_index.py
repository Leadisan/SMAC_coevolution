"""Decision provenance, policy changes and exposure, separate from holdout scoring."""
from evidence3 import *
from collections import Counter
import csv
def make():
    lines=['# P3 决策索引','','点击阶段名查看原始输入，点击技能数量查看原始输出。每队前四行是提前提交的课程，第一轮为预定和连续反馈共用。full 使用最近测量，late 只在第四轮接收新反馈。表中开发成绩在训练结束后填入。预定课程制定时只看到了基座数据。','',
    '技能符号与动作编号见[实验方法](METHOD.md)。可区分动作的特征只说明有机会影响决策。是否改变结果见[逐技能关闭实验](skills.csv)。']
    table=[]
    for s in SEEDS:
        d=root(s)
        lines+=['',f'## 团队 {s}','','| 阶段 | 新增 / 修改 | 库中技能 / 动作特征 | 训练后开发成功局 / 1024 | 提出的新技能 |','|---|---:|---:|---:|---|']
        for k in ['open1','open2','open3','open4','full2','full3','full4','late4']:
            acc=load(d/'calls'/k/'accepted.json')
            file=f"{s}/calls/{k}/{acc['attempt']}"
            q=load(d/(k+'.json'))
            plan=acc['answer']
            new=len(plan['invent'])
            rev=len(plan['revise'])
            names=', '.join(v['name'] for v in plan['invent']) or '—'
            names=names.replace('|',' / ').replace('\n',' ')
            lines.append(f"| [{k}]({file}/prompt.txt) | [{new} / {rev}]({file}/response.json) | {len(q['bank'])} / {dim(q['bank'])} | {q['dev']['wins']} | {names} |")
            table.append(dict(team=s,phase=k,new=new,revised=rev,count=len(q['bank']),features=dim(q['bank']),
                seen=sum(v[1]>0 for v in q['dev']['usage']),wins=q['dev']['wins'],names=names,diagnosis=plan['diagnosis'],prediction=plan['prediction']))
    (W/'DECISIONS.md').write_text('\n'.join(lines)+'\n')
    with (W/'decisions.csv').open('w',encoding='utf-8-sig')as f:
        wr=csv.DictWriter(f,list(table[0]))
        wr.writeheader()
        wr.writerows(table)
    summary={}
    for phase in sorted(set(row['phase']for row in table)):
        group=[x for x in table if x['phase']==phase]
        summary[phase]={k:sum(x[k]for x in group)for k in ['new','revised','count','features','seen','wins']}
    save_json(W/'decision_summary.json',summary)
    print(summary)
if __name__=='__main__':make()
