"""Offline reader for existing V14 outputs; never supplies evidence to the planner."""
import sys, time, subprocess, json, fcntl, traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent
F=HERE.parents[1]/'runs/bicoskill_v14_1m_s7100'
CONTEXT=HERE.parent/'20261220_v14_context'
AUDIT=HERE.parent/'20261220_bicoskill_paired'
def read(f):return json.loads(f.read_bytes())
def run(path,*args):subprocess.run([sys.executable,'-B',str(path),*args],check=True)
def link(f):return '../../runs/'+F.name+'/'+str(f.relative_to(F))
def raw(f):
    r=read(f)
    dest=link(f.parent/r['attempt'])
    return f'[输入]({dest}/prompt.txt) · [输出]({dest}/response.json)'
def make(calls):
    info=['# BiCoSkill V14 的规划、训练和部署记录','',time.strftime('%Y-%m-%d %H:%M:%S %z'),'',
          '[服务器进度]('+link(F/'V14_STATUS.md')+') · [全部已验收的模型输入和输出](../20261220_v14_context/ALL_CALLS.md) · [s7400 中文说明](../20261220_v14_context/S7400.md)','',
          f'已有 {len(calls)}/352 次通过校验的规划。下表按 D 组的实际执行顺序列出每次实验输入与输出。各轮选题前三次调用由 C、D 共用，接下来的续训和部署由 D 独立决策。','']
    terminal=F/'main.exit'
    if terminal.exists() and terminal.read_text().strip()=='0' and (F/'tests_complete.json').exists():
        info+=['[实验报告]('+link(F/'V14_REPORT.md')+')']
        if (AUDIT/'v14_verified.json').exists():
            v=read(AUDIT/'v14_verified.json')
            info+=['[终局核验](../20261220_bicoskill_paired/v14_verified.json)','',
                  '| 主面板对照 | D 胜局 | 对照胜局 | 救回 | 丢掉 | 净胜差 |','|---|---:|---:|---:|---:|---:|']
            for name in ['A','B','C','r1']:
                d=v['panels']['blind_512']['contrasts']['D-'+name]
                info.append(f"| {name} | {d['wins']}/{d['n']} | {d['ref']} | {d['saved']} | {d['lost']} | {d['net']:+} |")
    else:
        info+=['独立测试尚未完成并核验。试训选择、部署候选和练习队伍的开发记录均不能用作最终盲测结果。']
    for r in [2,3]:
        info+=['',f'## 第 {r} 轮','',
               '| 种子 | 查轨迹 | 初稿 | 回放后修订 | 续训 | 部署前查轨迹 | 重排 | 挑选部署 |','|---|---|---|---|---|---|---|---|']
        stage=[]
        for s in range(7100,7900,100):
            d=f'demand_s{s}_adaptive_{r}'
            p=f'deploy_s{s}_D_{r}'
            names=['survey_'+d,'draft_'+d,d,'continue_'+p,'survey_'+p,p,'select_'+p]
            info.append('| '+str(s)+' | '+' | '.join(raw(calls[n]) if n in calls else '—' for n in names)+' |')
            if 'continue_'+p not in calls:continue
            choice=read(calls['continue_'+p])['answer']['choice']
            task=read(calls[d])['answer'][choice]
            f=F/f'seeds/s{s}/decisions/D_plan{r}.json'
            row=f"| {s} | {choice} · {task['name'].replace('|','/')} | {task['metric']} |"
            if f.exists():
                h=read(f)['history'];a=h['active']
                entry=a['at8']
                row+=f" {entry['mean']} / {entry['n']} | {h['unit']['net']:+} | {h['confirm']['net']:+} | [{h['choice']}]({link(f)}) | {h['selection'].get('practice','—')} |"
            else:row+=' — | — | — | — | — |'
            stage.append(row)
        if stage:
            info+=['','| 种子 | 续训对象 | 指标 | +8 步均差 / 可测局 | 单元净胜差 | 提名确认净胜差 | 实际采用 | 练习 |',
                   '|---|---|---|---:|---:|---:|---|---|',*stage]
    info+=['','单元比较在独立 128 个开发开局中把新技能加在现役之前。每种指标的正方向表示该目标改善。提名在另外 192 个开发开局确认，净负回退。练习部署单列，第三轮不再指定新练习队伍。各种子复用同一批开局。']
    f=HERE/'LIVE.md'
    tmp=f.with_suffix('.pending')
    tmp.write_text('\n'.join(info)+'\n')
    tmp.replace(f)
def main():
    last=None
    watch='--watch' in sys.argv
    if watch:
        lock=(HERE/'readout.lock').open('a')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        calls={x.parent.name:x for x in (F/'calls').glob('*/accepted.json')}
        status=(F/'main.exit').read_text().strip()
        plans=len(list((F/'seeds').glob('*/decisions/D_plan?.json')))
        key=(len(calls),plans,status)
        if key!=last:
            try:
                run(CONTEXT/'export_calls.py')
                run(HERE/'measured_combos.py')
                make(calls)
                last=key
            except Exception:
                traceback.print_exc()
                if not watch:raise
        if not watch:return
        if status=='0' and (F/'launch.exit').read_text().strip()=='0' and (F/'tests_complete.json').exists():
            run(AUDIT/'crosscheck.py','14','--verify')
            make(calls)
            return
        if status not in ('running','0',''):raise SystemExit('V14 exited '+status)
        time.sleep(75)
if __name__=='__main__':main()
