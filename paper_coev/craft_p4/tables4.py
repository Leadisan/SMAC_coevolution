from score4 import *
def interval(v):return f'[{v[0]:+.2f}, {v[1]:+.2f}]'
def table():
    scores=load(W/'scores.json')
    labels=dict(full='连续反馈',late='仅末轮反馈',open='预定课程',ppo='全员 PPO',stats='统计规则',matched='同配置重放',yoked='异配置重放')
    md=['# 第四轮留出评测表','',
      '每个方法、每种测试条件各 16 个训练团队，每队 2,048 局，总计 32,768 局。差值一律为连续反馈减比较组，单位为百分点。挽回和损失分别指同一开局只有连续组获胜和只有比较组获胜。正、平、负按逐队净胜局计。','',
      '主要比较给出双侧 95% 区间和八项共同控制家族错误率 5% 的 Bonferroni 区间。重放包含团队间依赖，区间仅供描述。以下各表均使用固定末轮，除非另注。','']
    for panel,heading in [('id','训练配置上的全新布局'),('ood','从未训练过的队友能力组合')]:
        s=scores[panel]; rate=s['rate']
        md.extend(['## '+heading,'',
        '| 方法 | 成功局 | 完成率 | 差值 | 95% 区间 | 校正区间 | 挽回 / 损失 | 正 / 平 / 负 |',
        '|---|---:|---:|---:|---|---|---:|---:|'])
        for arm,name in labels.items():
            k=arm+'4'
            line=f"| {name} | {s['wins'][k]:,} | {rate[k]:.2f}% |"
            if arm=='full':
                md.append(line+' — | — | — | — | — |')
                continue
            d=s['contrasts'][arm]
            adj=interval(d['adjusted']) if 'adjusted'in d else '—'
            md.append(line+f" {d['pp']:+.2f} | {interval(d['ci95'])} | {adj} | {d['saved']:,} / {d['lost']:,} | {d['positive']} / {d['tied']} / {d['negative']} |")
        md.append('')
    s=scores['id']
    md.extend(['## 学习过程','',
      '| 方法 | 第一轮 | 第二轮 | 第三轮 | 第四轮 | 第 2 至 4 轮平均差 | 描述性 95% 区间 |',
      '|---|---:|---:|---:|---:|---:|---|'])
    for arm,name in labels.items():
        x=' | '.join(f"{s['rate'][arm+str(i)]:.2f}%"for i in range(1,5))
        d=s['contrasts'].get('r234_'+arm)
        md.append(f'| {name} | {x} | '+(f"{d['pp']:+.2f} | {interval(d['ci95'])} |" if d else '— | — |'))
    md.extend(['','## 末轮推理干预','',
      '锁定连续组全部权重，禁用部分特征或回退旧技能的门控。差值为原策略减干预后的策略，不包括重训适应。','',
      '| 干预 | 成功局 | 完成率 | 差值 | 描述性 95% 区间 |','|---|---:|---:|---:|---|'])
    for k,name in [('new_off','停用末轮新增'),('previous_gate','旧技能恢复第三轮触发条件'),('all_off','停用全部附加特征')]:
        d=s['contrasts'][k]
        md.append(f"| {name} | {s['wins'][k]:,} | {s['rate'][k]:.2f}% | {d['pp']:+.2f} | {interval(d['ci95'])} |")
    md.extend(['','## 各训练配置到各测试配置的迁移','',
       '三位编码依次是战士有备用木材、采集者延迟四步、矿工升级后移动受限。1 表示有此条件。每行汇总四个训练种子。各列为完成率百分数。','',
       '| 训练→测试 | 局数 | '+' | '.join(labels.values())+' |',
       '|---|---:|'+'---:|'*len(labels)])
    for r in csv.DictReader((W/'profiles.csv').open(encoding='utf-8-sig')):
        v=' | '.join(f'{float(r[k]):.2f}'for k in labels)
        md.append(f"| {int(r['source']):03b} → {int(r['target']):03b} | {r['n']} | {v} |")
    md.extend(['','## 阶段覆盖','',
       '每个开局按实际发生过的事件计一次。两个供木对象栏分别统计由战士和采集者向矿工送过木材的局数，两人可能同时送出。','',
       '| 测试 | 策略 | 获木 | 换镐 | 采铁 | 交铁 | 成剑 | 战士供木 | 采集者供木 | 重复供木 |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    rows=list(csv.DictReader((W/'stages.csv').open(encoding='utf-8-sig')))
    for panel in ['id','ood']:
        for k in (['base','full1','full2','full3'] if panel=='id'else [])+[h+'4'for h in labels]:
            y=[r for r in rows if r['method']==k and r['panel']==panel]
            v=' | '.join(f'{sum(int(r[a])for r in y):,}'for a in ['wood_to_miner','pickaxe','mined','delivered','forged','w_to_m','f_to_m','duplicate'])
            label=labels[k[:-1]]+' '+k[-1]if k!='base' else '共同基座'
            md.append(f'| {panel.upper()} | {label} | {v} |')
    (W/'TABLES.md').write_text('\n'.join(md)+'\n')
if __name__=='__main__':table()
