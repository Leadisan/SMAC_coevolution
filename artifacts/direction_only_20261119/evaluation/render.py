"""Readable results for one completed direction-only evaluation."""
from pathlib import Path
import sys
from layout import read, run

NAMES={'parent':'原走位器','strong':'固定强规则','control':'基础方向学习','revised':'GLM 引导方向学习'}

def ci(v): return f"{v['diff']*100:+.2f} [{v['ci95'][0]*100:+.2f}, {v['ci95'][1]*100:+.2f}]"

def render(r,split):
    d=read(run(r)/f'{split}_results.json'); n=d['scenes']; phase='独立确认' if split!='development' else '开发比较'
    out=[f"# 第 {int(r)} 轮方向策略{phase}",'',f"{n} 个场景、{d['games']} 场完整原生对局。三个方向学习种子共享同一组开局与强规则。下表沿用每次技能调用第一次出现改善走位的完整机会分母，未知暴露端点保留在内。",'', '|策略|实际降暴露并接回 / 机会|实际降覆盖 / 机会|多方向整链 / 多方向机会|四步死亡 / 机会|平均血盾损失|各头胜局|','|---|---:|---:|---:|---:|---:|---:|']
    for kind,card in d['cards'].items():
        t=card['total'];out.append(f"|{NAMES[kind]}|{t['joint']}/{t['opps']}（{card['rates']['joint']*100:.1f}%）|{t['actual']}/{t['opps']}|{t['multi_joint']}/{t['multi']}|{t['dead']}/{t['opps']}|{card['rates']['loss']*100:.2f}%|{', '.join(map(str,card['wins']))} / {n}|")
    out.extend(['','|引导策略相对基准，百分点与配对95%区间|整链|降覆盖|四步死亡|血盾损失|整局胜率|','|---|---:|---:|---:|---:|---:|'])
    for kind in d['cards']:
        key=f'revised_minus_{kind}'
        if key in d['pairs']:
            p=d['pairs'][key];out.append('|'+NAMES[kind]+'|'+'|'.join(ci(p[k]) for k in ('joint','actual','death','loss','win'))+'|')
    out.extend(['',f"同一开局连同全部训练种子成组重采样 {d['uncertainty']['resamples']:,} 次。门槛采用本次单侧 α={d['uncertainty']['alpha']:.6f} 的方向区间，并报告常规95%区间。死亡和血盾比较从首次可走位的决策前，跟踪到含该动作为第一步的固定四步末或原生终局。",'',f"联合机制判据{'通过' if d['local'] else '未通过'}。正式入库判据{'通过' if d['admit'] else '未通过'}。",'', '|逐项条件|结果|','|---|---|'])
    labels={'joint':'整链胜过强规则','actual':'降覆盖率差下界至少 −5 个百分点','death':'死亡率差上界至多 +3 个百分点','loss':'血盾损失差上界至多 +3 个百分点','win_parent':'胜率超过旧执行器','win_strong':'胜率超过强规则'}
    for k,v in d['criteria'].items():out.append(f"|{labels[k]}|{'通过' if v else '未通过'}|")
    out+=['',f"[全部计数、区间及分歧归类]({split}_results.json) · [逐局指标和首个方向分支]({split}_raw.json)",'']
    with (run(r)/f'{split}_REPORT.md').open('x') as f:f.write('\n'.join(out))

if __name__=='__main__': render(*sys.argv[1:])
