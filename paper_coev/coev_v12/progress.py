"""Monitor physical work. Blind outcomes are not accessed by this process."""
import time,sys,json
from collections import Counter
from pathlib import Path
O=Path(__file__).resolve().parents[1]/'runs/bicoskill_v12_1m_s5100'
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
    state=(O/'main.exit').read_text().strip() if (O/'main.exit').exists() else None
    if state is None:
        phase='等待 V11 正常结束并释放资源，V12 尚未开始正式训练。'
        if (O/'smoke0.log').exists():phase='正在进行独立 SC2 预检与协议校验。'
    elif state=='0':phase='已完成正式实验。请查看 [结果报告](V12_REPORT.md)。'
    elif state!='running':phase='主进程退出码 '+state+'，需要检查 [运行日志](main.log)。'
    else:phase='独立测试已锁定。' if total else '开发阶段，未开放盲测。'
    lines=['# BiCoSkill V12 当前进度','',time.strftime('%Y-%m-%d %H:%M:%S %z'),
        phase,'[实验方法](METHOD.md) · [接续日志](launch.log)',
        f"共用冻结基础库 8 × 45 万步。新增训练实跑约 {train:,} 步。有效规划调用 {calls}/312。",
        f"已完成 {jobs['train']} 个训练任务，{jobs['dev']} 个开发评估，{complete}/8 组已冻结部署。",
        f"独立评估完成 {jobs['test']}/{total} 项。" if total else "独立测试尚未开始。",
        f"当前 GPU 分配为 {dict(Counter(r['gpu'] for r in active.values()))}，共 {sum(r['size'] for r in active.values())} 个环境进程槽位。"]
    for seed in range(5100,5900,100):
        d=O/'seeds'/f's{seed}'/'decisions'
        lines.append(f"s{seed} 四组完成轮数 "+", ".join(f"{a} {len(list(d.glob(a+'_plan*.json')))}/3" for a in "ABCD")+"。")
    (O/'V12_STATUS.md').write_text('\n\n'.join(lines)+'\n')
if __name__=='__main__':
    status()
    while '--watch' in sys.argv:
        time.sleep(35)
        status()
