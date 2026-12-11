from pathlib import Path
import json
p=Path(__file__).resolve().parent
cards=json.loads((p/'deploy/cards.json').read_text())
prompt='''你是神族5v5游戏的部署指挥。此前的人类六项先验（接触、冷却期走位、火力分配、脱险、接替、重组）中，本轮验证第二项；你选择试训追猎者冷却返回攻击，候选辅助奖励0.025/0.01，对照为零。现在固定训练权重，只处理DEPLOY。不更改技能或训练；不读独立结果。
两个库：control、guided。每库可在 rule（始终用冻结原规则，无网络替换）、old（追猎者自己冷却>8且有合法攻击即可启动选项）、injured（相同且血盾比例≤0.8才启动）中选一个。两种选项都用同一种子的固定网络；不挑种子。数值是8个开发场景、3个训练种子上的配对统计，同场景重复不是新场景。优先整局胜负，局部数据仅解释能力，证据弱可选rule。不要宣称开火代理等于命中。能力卡：'''+json.dumps(cards,ensure_ascii=False,separators=(',',':'))+'''\n只返回JSON：{"control":"rule/old/injured三选一","guided":"rule/old/injured三选一","rule_wins":原规则8局胜局整数,"reason":"短理由，可引用一项局部证据","risk":"一条不确定性"}。'''
(p/'deploy/prompt.txt').write_text(prompt)
