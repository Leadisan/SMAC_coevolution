from common3 import *
import csv,math
from collections import Counter
s=load(W/'scores.json')
rates=s['rates']
c=s['contrasts']
names={'full':'连续反馈','open':'预定课程','ppo':'全员 PPO','stats':'统计规则','stats0':'统计规则仅特征','late':'仅末轮反馈','yoked':'跨队重放','first':'只用首轮方案','features':'仅动作特征','pay':'仅附加奖励'}
def ci(x):return f'[{x[0]:+.2f}, {x[1]:+.2f}]'
def pct(k):return f"{rates[k]:.2f}%"
def pp(k,which='ci95'):
    return f"{c[k]['pp']:+.2f} {ci(c[k][which])}"
def write(p,rows):
    (W/p).write_text('\n'.join(rows)+'\n')
teams=list(csv.DictReader((W/'teams.csv').open(encoding='utf-8-sig')))
lines=['# P3 完整对照表','','所有组每队 16 批，共 163,840 训练环境步。留出分母为每组 16 队 × 4,096 个开局。增益均按连续反馈减对照计算，单位为百分点。','',
       '| 同预算组别 | 成功局 | 完成率 | 差值与逐项 95% 区间 | 主要比较校正区间 | 挽回 / 损失 | 提高 / 不变 / 下降队数 |',
       '|---|---:|---:|---:|---:|---:|---:|']
extra={}
for arm,title in names.items():
 k=arm+'4'
 start=f"| {title} | {s['counts'][k]['success']:,} | {pct(k)} |"
 if arm=='full':lines.append(start+' — | — | — | — |');continue
 q='full4-'+k;t=c[q]
 band=ci(t['simultaneous']) if arm in ['open','ppo','stats']else '—'
 lines.append(start+f" {pp(q)} | {band} | {t['saved']:,} / {t['lost']:,} | {t['positive']} / {t['tied']} / {t['negative']} |")
 d=np.array([int(v['full4'])-int(v[k]) for v in teams])/40.96
 m=t['positive']+t['negative']
 sign=min(1.,2*sum(math.comb(m,i)for i in range(min(t['positive'],t['negative'])+1))/2**m)
 loo=(d.sum()-d)/15
 extra[arm]=dict(median_pp=float(np.median(d)),leave_one_team_out=[float(loo.min()),float(loo.max())],two_sided_sign=sign)
lines+=['','## 训练过程与长期复核','','| 方法 | 共同基座 | 第一轮 | 第二轮 | 第三轮 | 第四轮 | 继续至 32 批 |','|---|---:|---:|---:|---:|---:|---:|']
for a in ARMS:
 lines.append('| '+names[a]+' | '+' | '.join(pct(k)for k in ['base']+[a+str(i)for i in range(1,5)]+[a+'_b32'])+' |')
lines+=['','## 其他配对比较','','下列均为未校正的辅助比较。第 2 至 4 轮均值按同一训练团队及同一开局先平均再重采样。','','| 连续反馈减对照 | 第二轮 | 第三轮 | 第 2–4 轮均值 | 32 批 |','|---|---:|---:|---:|---:|']
for a in ARMS[0:1]+ARMS[2:]:
 lines.append('| '+names[a]+' | '+' | '.join(pp(k)for k in ['full2-'+a+'2','full3-'+a+'3','mean234_'+a,'full_b32-'+a+'_b32'])+' |')
lines+=['','## 部署和训练机制','','关掉技能时共享网络与其他技能的参数不变。下表第一种比较关闭所有额外动作特征，第二种只关闭该轮新加入的技能。第三种保留新技能并把旧技能的触发条件还原到上一轮。','','| 保持训练后参数不变 | 减去当前分支后的完成率 | 原部署减关闭或还原后，百分点 |','|---|---:|---:|']
for a in ['full','open','stats','stats0','late','yoked']:
 lines.append(f"| {names[a]}第四轮，关闭所有附加分支 | {pct(a+'_off')} | {pp(a+'4-'+a+'_off')} |")
for i in '1234':
 for prefix,tag in [('block_new','关闭本轮新增技能'),('previous_gate','还原旧技能的触发条件')]:
  lines.append(f"| 连续反馈第 {i} 轮，{tag} | {pct(prefix+i)} | {pp('full'+i+'-'+prefix+i)} |")
lines+=['','## 轨迹事件','','每列为符合条件的局数。重叠交接指战士在收到一种物资的同一步发出另一种请求。所有方法使用相同初态。','','| 版本 | 第 8 步已完成 | 第 9 步前后材料已齐（含第 9 步） | 战士自采 | 远程送木 | 重叠交接 | 成功 |','|---|---:|---:|---:|---:|---:|---:|']
for k in ['base','full1','full2','full3']+[a+'4' for a in names]:
 row=s['counts'][k]
 lines.append('| '+ ('基座' if k=='base'else names[k[:-1]]+' '+k[-1])+' | '+' | '.join(f'{row[x]:,}'for x in ['by8','holding_by9','local','remoteW','overlap','success'])+' |')
lines+=['','[逐局配对](paired.csv) · [逐队](teams.csv) · [逐技能](skills.csv) · [原始统计](scores.json) · [逐队符号与留一法](sensitivity.json)']
save_json(W/'sensitivity.json',extra)
write('TABLES.md',lines)
print(extra['open'])
