from statistics import mean
from native_groups import HERE,read,write
import random
def boot(values):
    rng=random.Random(501)
    means=sorted(mean(rng.choices(values,k=len(values))) for _ in range(2000))
    return [round(means[49],2),round(means[1949],2)]
def present():
    data=read(HERE/'delayed_effect.json');assert len(data['cases'])==283
    rows=['','## 为什么五拍换血下降而整局胜率上升','',
          '以下是复核胜负后对相同录像的事后诊断。每对都观察到相同的实际时间，遇终局截在两支中较早的一支，因此没有仅保留长局。以候选减原部署计算，下表列触发的283局平均差。全队血盾优势还计入了护盾恢复。','',
          '| 启动后上限（决策步） | 两支均完整达到该时长 | 我方减敌方血盾优势变化 | 该变化的场景重采样95%区间 | 保护者血盾变化 | 我方减敌方存活人数变化 |',
          '| --- | --- | --- | --- | --- | --- |']
    bands={}
    for h,i in data['all_triggered'].items():
        d=i['mean_deltas']
        bands[h]=boot([r['delta'][h]['hp_lead'] for r in data['cases']])
        rows.append(f"| {h} | {i['full_window']} | {d['hp_lead']:+.2f} | {bands[h]} | {d['front_hp']:+.2f} | {d['unit_lead']:+.3f} |")
    rows+=['','这组时间曲线记录改变策略后实际发生的净效应，尚不能把所有后续收益唯一归因于换位、仇恨转移或某一攻击者。[完整离线窗口与翻盘分组](delayed_effect.json)。']
    path=HERE/'RESULTS_ZH.md';s=path.read_text().split('\n## 为什么五拍换血下降而整局胜率上升')[0]
    path.write_text(s.rstrip()+'\n'+'\n'.join(rows)+'\n')
    write(HERE/'delayed_exchange_intervals.json',bands)
    print('\n'.join(rows[7:]))
if __name__=='__main__':present()
