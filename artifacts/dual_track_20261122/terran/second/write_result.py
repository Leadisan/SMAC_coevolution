from audit_round import HERE,read
def pair(z,key):
    a,b=z['local'][key];return f'{a} → {b}'
def main():
    dev=read(HERE/'development_summary.json')['all'];fresh=read(HERE/'fresh_summary.json')
    h=fresh['all'];parts=fresh['by_group']
    lines=['# 人族第二轮 · 一拍建立第二个射位','',
       '本轮单独回答一名健康帮手能否在一次移动后真正进入同伴所在的射程。原部署为第一轮的 join_line。首次友军减员只用来诊断原部署的轨迹，运行中的技能不知道下一拍谁会死亡。','',
       '启动时已有一名就绪队友正对可合法点选的敌方地面目标开火，队内尚无可同时就绪、入射程且合法点选同靶的一对射手。帮手至少有 70% 血量，已有或即将释放的一发受保护。只有一拍合法方向预计能进入射程，且原动作不能达成相同结果、没有新增可见威胁或挤占队友位置时才移动。每局最多干预这一拍，随后交还原部署。','',
       '| 比较 | 原部署 → 新技能胜局 | 改令局 | 原未胜且改令 | 挽回 / 丢胜 |',
       '|---|---:|---:|---:|---:|',
       f"| 152 个开发开局中全部 {dev['n']} 个有机会的开局 | {dev['before']} → {dev['after']} | {dev['changed']} | {dev['altered_nonwins']} | {dev['rescued']} / {dev['lost']} |"]
    for k,z in parts.items():
        lines.append(f"| 新开局第 {k[-1]} 组（12 局） | {z['before']} → {z['after']} | {z['changed']} | {z['altered_nonwins']} | {z['rescued']} / {z['lost']} |")
    lines += [f"| 全部 36 个新开局 | **{h['before']} → {h['after']}** | {h['changed']} | {h['altered_nonwins']} | {h['rescued']} / {h['lost']} |",'',
       f"开发复演只在原轨迹存在实际改令机会的 {dev['n']} 个开局中比较，同一批剩余 {152-dev['n']} 个开局的基准轨迹没有达到该条件。开发实际改令中，{dev['changed_before_or_at_observed_first_loss']} 局发生在首个可观测减员之前或当拍，{dev['changed_after_first_loss']} 局在之后，另有 {dev['changed_no_observed_first_loss']} 局未在连续两拍间看到我方减员。",'',
        '| 在出现实际改令的开局里核验 | 开发原 → 新 | 独立原 → 新 |','|---|---:|---:|']
    for key,label in [('helper_moved','下一拍帮手实际位移'),('next_helper_legal','下一拍帮手可以合法点选原敌人且入原生射程'),
                      ('next_both_legal','下一拍两人均可合法点该敌人且入原生射程'),('four_both_ready','随后四拍内两人同时就绪并可攻击同靶'),
                      ('four_helper_bound_target_release','帮手对绑定目标发出攻击命令且武器重置的总次数'),('four_helper_any_release','帮手全部武器释放次数')]:
        lines.append(f"| {label} | {pair(dev,key)} | {pair(h,key)} |")
    lines+=['',f"上述四拍指标采用实际轨迹并记录截短窗口。下一拍重新观测时，帮手出现至少一个新可见威胁的开局数，开发为 {dev['new_exposure_counts'][0]} → {dev['new_exposure_counts'][1]}，独立为 {h['new_exposure_counts'][0]} → {h['new_exposure_counts'][1]}。敌方也会移动，当前预测需要下一拍核验。武器重置按前一拍指向绑定敌人的命令作近似归因。",'',
        '两条命令相同的开局也计入独立分母。36 对独立开局覆盖新的三个种子段，逐局核对初态、合法菜单、首次动作分岔、完整轨迹和游戏回放。该批规模只用于机制复核。']
    lines+=['','两条开发反例进一步限定机制。272222015 第 10 拍，u1 从停驻改为南移，下一拍与 u3 均能点选 e2，四拍内 u1 两支都没有对 e2 提交命令并开火，整局仍由负转胜。272222035 第 11 拍，u0 从停驻改为西移，随后与 u1 均能点选 e2。u0 对 e2 的开火代理从 0 增至 2 次，自己总发射两支都为 2 次，四拍末全队血量 457.98 → 451.98，整局由胜转负。新技能使接应者获得指定目标的射位，具体换靶是否有利还取决于它放弃了哪个机会。']
    (HERE/'人族第二射位训练结果.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
