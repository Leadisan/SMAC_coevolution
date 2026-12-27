"""No test wins are read for the live progress report."""
from pathlib import Path
import time
import json
from .stage1 import DIR, read
from .replicas import STARTS,run_dir

def lines(folder):
    return sum(p.stat().st_size//len('skill_train ok\n') for p in folder.glob('*.steps'))

def status():
    now=time.strftime('%Y-%m-%d %H:%M:%S %Z')
    rows=['# BiCoSkill V9 主实验进度','',f'更新于 {now}。模型请求固定为 gpt-6.3-astra，推理强度 high。','',
          '主比较为双向协同与训练后集中重排。预定课程组在训练前锁定三次 GPT 需求。'
          '三组每个种子各 100 万示范及训练步，另记开发测量成本。','',
          '| 种子 | 基础库进度 / 450000 | 双向轮次 | 解耦训练轮次 | 预定课程训练轮次 |',
          '|---|---:|---:|---:|---:|']
    for seed in STARTS:
        d=run_dir(seed)
        bc=sum(p.stat().st_size//len('demo ok\n') for p in (d/'ledgers/s1_bc_demo').glob('*.steps'))
        n=bc+sum(lines(d/'ledgers'/k) for k in ('s1a_atomic','s1b_coop'))
        done=[len(list((d/'decisions').glob(a+'_r?_state.json'))) for a in ('full','decoupled','precommit')]
        rows.append('| '+str(seed)+' | '+str(n)+' | '+' | '.join(str(v)+'/3' for v in done)+' |')
    jobs=DIR/'jobs'
    rows.extend(['',f"已验证的正式模型响应 {len(list((DIR/'calls').glob('*/accepted.json')))}/60，含冻结技能库规划对照。",''])
    if (DIR/'test_lock.json').exists():
        count=len(read(DIR/'test_lock.json')['jobs'])
        rows.append(f"测试方案已锁定，完成 {len(list(jobs.glob('test_*/success.json')))}/{count} 份独立评估。")
    else:
        rows.append('尚未开启盲测。训练和开发成绩均不用于宣称主结论。')
    rows+=['','## 正在执行的任务','']
    for inp in sorted(jobs.glob('*/input.json')):
        d=inp.parent
        if (d/'success.json').exists() or not (d/'job.log').exists():
            continue
        if read(inp)['kind']=='train':
            detail=str(lines(d/'ledgers/train'))+' 原生步'
        else:
            detail='逐局配对评估'
        rows.append(f'- {d.name}，{detail}')
    rows.extend(['','[主协议](protocol.json) · [训练重复](replication_plan.md) · [运行日志](main.log)'])
    if (DIR/'V9_REPORT.md').exists():
        rows+=['','[查看已复核的正式结果](V9_REPORT.md)']
    tmp=DIR/'V9_STATUS.tmp'
    tmp.write_text('\n'.join(rows)+'\n')
    tmp.replace(DIR/'V9_STATUS.md')

if __name__=='__main__':
    import sys
    while True:
        status()
        if '--watch' not in sys.argv:
            break
        time.sleep(30)
