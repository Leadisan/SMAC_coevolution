"""Lightweight progress from journals, without outcome access before all tests finish."""
import sys
import time
import json
from collections import Counter
from pathlib import Path
O=Path(__file__).resolve().parents[1]/'runs/bicoskill_v10_1m_s3100'
def status():
    rows=[]
    active={}
    gpu=Counter()
    jobs=Counter()
    for line in ((O/'queue.jsonl').read_text().splitlines() if (O/'queue.jsonl').exists() else []):
        try:r=json.loads(line)
        except ValueError:continue
        if r['event']=='start':
            active[r['tag']]=r
            gpu[r['gpu']]+=1
        if r['event']=='exit':
            active.pop(r['tag'],None)
            if r['code']==0:jobs[r['tag'].split('_')[1]]+=1
    total=0
    for i,p in enumerate(sorted((O/'seeds').glob('s*'))):
        n=0
        for name,size in [('s1_bc_demo',8),('s1a_atomic',15),('s1b_coop',15)]:
            n+=sum(f.stat().st_size//size for f in (p/'ledgers'/name).glob('*.steps'))
        total+=n
        d=p/'decisions'
        stage='完成' if (p/'stage1.exit').read_text().strip()=='0' else '训练中'
        values=[len(list(d.glob(k+'*.json'))) for k in ('full_plan','precommit_plan')]
        rows.append(f'| {p.name} | {i%4} | {n:,} | {stage} | {values[0]}/3 | {values[1]}/3 |')
    steps=0
    for f in (O/'jobs').glob('s*_train_*/ledgers/train/worker_*.steps'):
        steps+=f.stat().st_size//15
    n_calls=len(list((O/'calls').glob('*/accepted.json')))
    lock=O/'test_lock.json'
    text='所有方案封存前不读取测试结果。'
    if lock.exists():
        num=len(json.loads(lock.read_text())['jobs'])
        text=f"部署已封存，独立评估完成 {jobs['test']}/{num} 项。"
    if (O/'V10_REPORT.md').exists():text+=' [完整结果](V10_REPORT.md)'
    lines=['# BiCoSkill V10 进度','',time.strftime('更新于 %Y-%m-%d %H:%M:%S %Z。')+'指定 gpt-6.3-astra，high。','',
        f'基础训练 {total:,} / 3,600,000 步。后续分支与重训对照去重后已执行 {steps:,} 步。有效 GPT 请求 {n_calls}/88。','',
        '| 种子 | 基础库 GPU | 示范及训练步 | 基础库 | 双向重排 | 预定重排 |','|---|---:|---:|---|---:|---:|',*rows,'',
        text,'','## 正在运行的二阶段任务','']
    for tag,r in active.items():lines.append(f"- GPU {r['gpu']}，{r['size']} 个环境，{tag}")
    if not active:lines.append('本次采样无正在执行的二阶段 SC2 任务。')
    lines+=['','[基础训练](BASE.md) · [方法](METHOD.md) · [调度日志](main.log) · [V9 诊断](../../reviews/20261218_v9_main/WHY_V9.md)']
    tmp=O/'status.tmp'
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(O/'V10_STATUS.md')
if __name__=='__main__':
    status()
    while '--watch' in sys.argv:
        time.sleep(45)
        status()
