"""Human-readable decision lineage and measured training exposure."""
from controls import *
from collections import Counter
def generate():
    lines=['# 从观测到执行的决策记录','','同一行先给训练前的开发证据和教学决策，再给两批训练完成后的开发数据。全部为开发开局，不能作为测试结果。点击轮次可查看模型收到的实际输入，点击右侧链接可看原始输出。','',
    '战术按 0 到 7 类开局排列。s、w 为先石、先木的远程路线，l、r 为先石自采和先木并行。数字表示时限。能力需求依次显示角色、适用域、目标、截止步、奖励强度和样本权重，括号内为两批覆盖的活跃动作数与期限内正向目标事件数。事件数不能直接当作成功率。']
    roles={'table':'前往工作台','local':'战士自采','ore':'矿工采石','timber':'采集者取木'}
    goals={'acquire':'完成','navigate':'靠近','aim':'对准','handoff':'交接','finish':'团队成功','urgency':'耗时代价'}
    num=Counter()
    tally=Counter()
    for s in SEEDS:
        d=root(s)
        lines+=['',f'## 团队 {s}','','| 阶段与输入 | 训练前后制剑数 / 1024 | 练习战术与占比 | 能力需求与实际覆盖 | 输出 |',
                '|---|---:|---|---|---|']
        for k in ['open1','open2','open3','open4','full2','full3','full4','late4']:
            acc=load(d/'calls'/k/'accepted.json')
            spec=acc['answer']
            a=load(d/(k+'.json'))
            parent=load(d/(a['parent']+'.json'))
            path=f"{s}/calls/{k}/{acc['attempt']}"
            before=parent['card']['best_total']
            after=a['card']['best_total']
            summary=[]
            for i,t in enumerate(spec['demands']):
                counts=[sum(v['hits'][i][field] for v in a['ledger']) for field in ['steps','events']]
                summary.append(f"{roles[t['skill']]} · {t['where']} · {goals[t['goal']]} ≤{t['due']} · {t['extra']}% · {t['weight']}%（{counts[0]}/{counts[1]}）")
                group=k[:-1]
                tally[(group,t['goal'])]+=1
                num[group]+=1
            practice=' '.join(spec['routes'])+f" · {spec['blend']}%"
            contracts='<br>'.join(summary)or '仅基础奖励'
            lines.append(f'| [{k}]({path}/prompt.txt) | {before} → {after} | {practice} | {contracts} | [输出]({path}/response.json) |')
        lines+=['','open2 至 open4 的模型调用时只有基座测量，表中训练前后的实际制剑数在执行后加入。full1 使用 open1。']
    (OUT/'DECISIONS.md').write_text('\n'.join(lines)+'\n')
    receipts=[load(p)for p in OUT.glob('22*/calls/*/try_*/result.json')]
    extra=[load(p)for p in OUT.glob('prefetch/*/calls/*/try_*/result.json')]
    attempts=receipts+extra
    accounting=dict(accepted=128,attempts=len(attempts),failed=sum(x['status']!='complete'for x in attempts),
                 unused_preloads=len(extra),requested=dict(Counter(x['model_requested'] for x in attempts)),
                 model_reported=dict(Counter(str(x.get('model_reported'))for x in attempts)),
                 tokens={k:sum((x.get('usage') or {}).get(k,0)for x in attempts)for k in ['input_tokens','output_tokens','reasoning_output_tokens']},
                 by_group={g:{h:tally[(g,h)]for h in GOALS}for g in num})
    assert sum(1 for p in OUT.glob('22*/calls/*/accepted.json'))==128
    save_json(OUT/'requests.json',accounting)
    print(accounting)
if __name__=='__main__':generate()
