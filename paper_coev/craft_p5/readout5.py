from choices import *
import csv,collections
def read(stem):
    with (W/(stem+'.csv')).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def pct(x):return f"{x['rate']:.2f}%"
def gap(x,k='ci95'):
    lo,hi=x[k];return f'[{lo:+.2f}, {hi:+.2f}]'
def summarize():
    q=load(W/'scores.json')
    x=q['id']
    roles=read('switch');preds=read('forecasts')
    total=[]
    for k in ['single_switch','GPT_switch','package_switch']:
        total.append(sum(v[k]=='True'for v in roles))
    both=lambda k:sum(all(float(v[k+str(i)])>0 for i in range(2))for v in roles)
    rep=lambda k:sum(all(float(v[n+k+str(i)])>0 for i in range(2)for n in ['confirm','test','retrain'])for v in roles)
    signed=lambda n:sum(float(v[n+'0'])*float(v[n+'1'])>0 for v in roles)
    singles=sum(min(float(v['single_e']),float(v['single_l']))>0 for v in roles)
    g_switch=sum(preds[i]['rankGPT']!=preds[i+1]['rankGPT']for i in range(0,32,2))
    u=reversed([])
    lines=['# Craftax-Coop 第五轮实验数据','']
    a=lines.append
    a('16 个独立预训练种子各配早期和后期矿工。同对战士、采集者的初始参数完全相同。每种方法在 32 支队伍上各测 2,048 个相同的新开局。下表总计 65,536 局，独立训练单位为 16 对。除采铁率检验外，主要终点均为在 18 步内实际制出铁剑。')
    a('\n## 七项事前比较\n')
    a('前项减后项，差及区间单位均为百分点。两维配对 bootstrap 同时重采样初始种子对和公用布局，20,000 次。末列给出控制七项比较族错误率后的判断。')
    a('\n|对比|净差|挽回 / 丢失|正 / 平 / 负种子|普通 95% 区间|校正区间|判定|\n|---|---:|---:|---:|---:|---:|---|')
    for k,label in zip(['mining','own_x','generation','selection','pre','late','stats'],['矿工后期减早期的采铁率','本侧 GPT 方案减交换方案','GPT 生成减统计生成','同池 GPT 首选减统计首选','连续减预定','连续减仅末轮','连续减统计']):
        v=q['primary'][k]
        result='支持正增益' if v['adjusted'][0]>0 else ('支持负差'if v['adjusted'][1]<0 else '不确定')
        a(f"|{label}|{v['pp']:+.2f}|{v['saved']} / {v['lost']}|{v['positive']} / {16-v['positive']-v['negative']} / {v['negative']}|{gap(v)}|{gap(v,'adjusted')}|{result}|")
    a('\n矿工干预按每侧 32,768 局比较。第二项是两侧配对训练交互差的一半，正值代表各用各自方案平均更好。单侧都有正差才符合预期方向的严格换序。生成与排序分别使用不同请求，排序不会改写主训练路径。')
    a('\n## 矿工冻结，另外两人各训练三批\n')
    a(f"起点采铁率 {x['mined']['early']:.2f}% → {x['mined']['late']:.2f}%，制剑率 {x['base']['early']:.2f}% → {x['base']['late']:.2f}%。第二次复训重新抽取训练开局及采样随机数，使用相同 2,048 个未见测试布局。")
    a('\n|策略|早期矿工|后期矿工|首次制剑|首次总率|独立复训|\n|---|---:|---:|---:|---:|---:|')
    for k,label in zip(DIAG+['rankGPT','rankStat','per','shared'],['本侧 GPT','另一侧 GPT','本侧统计','另一侧统计','无追加程序','同池 GPT 选择','同池统计选择','确认集分别选优','确认集共同选优']):
        v=x[k];a(f"|{label}|{v['early']:.2f}%|{v['late']:.2f}%|{v['wins']:,}|{pct(v)}|{pct(q['rep'][k])}|")
    a(f"\n匿名排序中，GPT 在 {g_switch}/16 对选择了不同的整包。测试集中有 {signed('test')}/16 对的两套 GPT 方案发生严格名次反转，其中 {both('test')} 对符合 GPT 为各自队伍定制的方向。确认、测试和第二次训练三者都符合该方向的有 {rep('')}/16 对。五种整包中，按确认集分别选优有 {total[2]} 对选出不同方案，其中 {both('retrain_best')} 对在第二次训练中双侧严格复现排序。")
    a('\n## 单项能力复验\n')
    a('每对的两个 GPT 首轮方案拆成独立程序，门控、特征及奖励完全一致者去重。每次只训练一个额外程序，保留基础 PPO。每对另有纯 PPO 选项。先在新上下文中按同一组匿名候选预测，再做真实训练。确认集选优用了额外支线，只用于诊断。')
    a('\n|单项选择|早期矿工|后期矿工|独立复训总率|\n|---|---:|---:|---:|')
    for k,label in [('GPT','GPT 分侧'),('commonGPT','GPT 共用'),('statistics','统计分侧'),('PPO','不加技能'),('per','确认集分侧选优'),('shared','确认集共同选优')]:
        v=q['single'][k];a(f"|{label}|{v['early']:.2f}%|{v['late']:.2f}%|{pct(v)}|")
    a(f"\nGPT 分侧首选换项 {total[1]}/16 对。确认集分别选优换项 {total[0]}/16 对，其中 {singles} 对经重新训练和新开局后，仍各自严格优于另一侧首选。选优只在实际候选中进行。确认集如有并列，按事前候选顺序取第一。")
    a('\n## 主实验，全员持续更新\n')
    a('|方法|第一轮|第二轮|第三轮|第三轮制剑数|改变配置|\n|---|---:|---:|---:|---:|---:|')
    for k,l in zip(ARMS,['预定课程','连续反馈','全员 PPO','统计生成','仅末轮反馈','同阶段异队重放','同队异阶段重放']):
        a(f"|{l}|"+'|'.join(pct(x[k+str(i)])for i in [1,2,3])+f"|{x[k+'3']['wins']:,}|{pct(q['ood'][k+'3'])}|")
    a('\n预定和连续从同一首轮出发，二者都已看到同样的初始轨迹。仅末轮复用预定前两轮。重放只复制程序，保留本队的学习过程。配置迁移复用相同几何布局，替换能力标志，无新交互训练。')
    a('\n## 辅助对比\n')
    a('下列 95% 区间未做多重比较调整。关掉门控只改变执行，不重训。共同技能边际价值是同一个战士回炉程序相对无额外程序的训练收益，按单项选择结果追加。')
    a('\n|差值|百分点|95% 区间|\n|---|---:|---:|')
    for k,label in [('base','初始制剑率后期减早期'),('early','早期矿工下本侧减交换'),('mature','后期矿工下本侧减交换'),('retrain_x','复训本侧减交换'),('retrain_generation','复训 GPT 生成减统计'),('retrain_selection','复训 GPT 选择减统计'),('retrain_per','复训整包分侧选优减共同选优'),('single_per','复训单项分侧选优减共同选优'),('single_select','单项 GPT 选择减统计'),('same_skill_early','共同技能对早期矿工的增益'),('same_skill_late','共同技能对后期矿工的增益'),('same_skill_interaction','共同技能增益后期减早期'),('ppo3','连续减全员 PPO'),('matched3','连续减同阶段异队重放'),('cross3','连续减同队异阶段重放'),('mean23_open','第二三轮均值连续减预定'),('mean23_late','第二三轮均值连续减仅末轮'),('previous_gate','连续减恢复上一轮旧门控'),('new_off','连续减关闭末轮新增特征'),('all_off','连续减关闭全部额外特征')]:
        v=q['aux'][k];a(f"|{label}|{v['pp']:+.2f}|{gap(v)}|")
    for k,label in [('open3','预定'),('late3','仅末轮'),('stats3','统计'),('matched3','同阶段异队'),('cross3','同队异阶段'),('ppo3','全员 PPO')]:
        v=q['ood_diff'][k];a(f"|改变配置后连续减{label}|{v['pp']:+.2f}|{gap(v)}|")
    a('\n## 预算、边界与复核\n')
    seal=load(W/'sealed.json');calls=load(W/'requests.json')
    a(f"本轮每个种子先共同预训 32 批。18 批后复制战士和采集者，再配同种子第 18 或 32 批矿工。各分支重置 Adam。起点之后每个主方法每队另用 9 批，共 165,888 环境步和 45 次优化。单轮诊断支线每个用 55,296 环境步，不计入任何主组训练，不回流决策。实际封存 {len(seal['stages'])} 个主线与诊断检查点及 {len(seal['units'])} 个补充检查点。")
    a(f"\n指定 gpt-6.3-astra，推理档 high。接受 {len(calls)} 个独立请求，含配对提案、整包排序、单项选择各 16 个，预定后两轮、连续第二轮、连续第三轮、仅末轮各 32 个。共尝试 {len(list(W.glob('25*/calls/*/try_*/result.json')))} 次。CLI 回执未独立报告模型名，按请求参数记载。")
    a('\n定制三人 18 步制剑，共享状态、分立策略、原生环境步、固定动作掩码。各组环境预算相同，附加特征数和语言模型成本不同。统计规则使用轨迹相关性和样本外预测力，可能偏爱能反映终局的动作。GPT 获得机制说明、双方开发和采样摘要及轨迹实例。匿名候选仍有可识别风格。整包的生成和排序差距不可解释为对所有统计方法的优势。')
    for k in ['open1','full2','full3','stats1','stats3']:
        v=[load(root(s)/(k+'.json'))for s in SEEDS]
        a(f"\n- {k} 平均有 {np.mean([dim(h['bank'])for h in v]):.1f} 个特征列。新增程序 {sum(len(h['plan']['invent'])for h in v)} 个，修订记录 {sum(len(h['plan']['revise'])for h in v)} 条。")
    a('\n[主要假设](primary.md) · [方法](method.md) · [单项复验](units.md) · [冻结记录](sealed.json) · [全部统计](scores.json) · [事件计数](events.csv) · [整包](bundles.csv) · [单项](single.csv) · [换序](switch.csv) · [预测](forecasts.csv) · [执行代码](../../craft_p5/)')
    (W/'TABLES.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':summarize()
