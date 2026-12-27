"""Monitor physical work. Blind outcomes are not accessed by this process."""
import time,sys,json
from collections import Counter
from pathlib import Path
O=Path(__file__).resolve().parents[1]/'runs/bicoskill_v11_1m_s4100'
def status():
    active={}
    jobs=Counter()
    for line in ((O/'queue.jsonl').read_text().splitlines() if (O/'queue.jsonl').exists() else []):
        try:r=json.loads(line)
        except ValueError:continue
        if r['event']=='start':active[r['tag']]=r
        if r['event']=='exit':
            active.pop(r['tag'],None)
            if r['code']==0:jobs[r['tag'].split('_')[1]]+=1
    train=sum(f.stat().st_size//15 for f in (O/'jobs').glob('*_train_*/ledgers/train*/worker_*.steps'))
    complete=len(list((O/'seeds').glob('*/plans.json')))
    calls=len(list((O/'calls').glob('*/accepted.json')))
    lock=O/'test_lock.json'
    total=len(json.loads(lock.read_text())['jobs']) if lock.exists() else None
    lines=['# BiCoSkill V11 当前进度','',time.strftime('%Y-%m-%d %H:%M:%S %z'),
        f"共用冻结基础库 8 × 45 万步。新增训练实跑约 {train:,} 步。有效规划调用 {calls}/80。",
        f"已完成 {jobs['train']} 个训练任务，{jobs['dev']} 个开发评估，{complete}/8 组已冻结部署。",
        f"独立评估完成 {jobs['test']}/{total} 项。" if total else "开发阶段，未开放盲测。",
        f"当前 GPU 分配为 {dict(Counter(r['gpu'] for r in active.values()))}，共 {sum(r['size'] for r in active.values())} 个环境进程槽位。"]
    for seed in range(4100,4900,100):
        d=O/'seeds'/f's{seed}'/'decisions'
        lines.append(f"s{seed} 双向重规划 {len(list(d.glob('full_plan*.json')))}/3，预定重规划 {len(list(d.glob('precommit_plan*.json')))}/3。")
    (O/'V11_STATUS.md').write_text('\n\n'.join(lines)+'\n')
if __name__=='__main__':
    status()
    while '--watch' in sys.argv:
        time.sleep(35)
        status()
