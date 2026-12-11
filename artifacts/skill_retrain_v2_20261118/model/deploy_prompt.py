from pathlib import Path
import json
base=Path(__file__).resolve().parent; d=json.loads((base/'deploy/cards.json').read_text())
rows={}
for a,r in d['arms'].items():
 c=r['total']
 rows[a]={'胜局_三个种子':[s['wins'] for s in r['seeds']],'调用数':c.get('invocations',0),'发生移动':c.get('moved',0),'随后原目标可攻':c.get('eligible',0),'首次停止':c.get('first_stop',0),'首次提交原目标攻击':c.get('first_bound',0),'本次技能移动后对原目标攻击且观察冷却重置':c.get('return',0),'绑定单位死亡每调用':round(c.get('owner_deaths',0)/max(1,c.get('invocations',0)),4),'每活跃步血盾损失比例':round(c.get('hp_loss',0)/max(1,c.get('active_steps',0)),4)}
s="""DEPLOY：神族5v5游戏，只允许查看以下全新的开发集，8个场景，三个种子在同一批场景重复。父库parent=上轮引导v8，control=原目标普通续训，revised=相同v8续训+你选择的0.1动作辅助项。三个库各选一项：rule=不接管，old=冷却>8且攻击合法时可启动，injured=同一条件且血盾比例<=0.8。不要挑单个种子，不改任何参数；保持所有合法动作。整局和局部能力必须分别评价。比较是否有机会、是否故意选择了停止、移动后对原目标合法攻击伴随冷却重置的调用数；不是实际命中。与不接管相比整局证据弱时可维持rule。不要把一个库的数据说成另一个库的效果。原规则在8场景中获胜："""+str(d['rule_wins'])+'。卡片：'+json.dumps(rows,ensure_ascii=False,separators=(',',':'))+'''。仅返回JSON：{"parent":"rule/old/injured三选一","control":"同上","revised":"同上","witness":{"rule_wins":整数,"revised_injured_moved":整数,"revised_injured_return":整数},"reason":"一句话，区分胜局与技能行为","uncertainty":"一句话"}。'''
(base/'deploy/prompt.txt').write_text(s)
