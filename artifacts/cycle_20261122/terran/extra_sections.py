"""Render late-development acceptance decisions directly from verified native paired results."""
from pathlib import Path
import json
P=Path(__file__).parent

def sections():
 out=[];f=P/'R5_candidates_vs_B.json'
 if f.exists():
  d=json.loads(f.read_text());labels={'enroll_startfit':'三种训练种子的启动条件投票','first_contact_package':'不加启动门控的三拍掩护','contest_heal':'只改一名射手，合力压过可见回血','volley_return':'按敌方可还击火力分靶','enroll_risk1':'胜算偏低时才改共同射程'};rows=[]
  for k,text in labels.items():
   q=d[k];v=q['all'];rows.append(f"| {text} | {v['base']} → {v['wins']}/{v['n']} | {v['gain']} / {v['lost']} | {q['medical']['base']} → {q['medical']['wins']}/{q['medical']['n']} | {q['ground']['base']} → {q['ground']['wins']}/{q['ground']['n']} | {v['exact_p']:.3f} |")
  vs=json.loads((P/'R5_contact_fit_confirmation.json').read_text()) if (P/'R5_contact_fit_confirmation.json').exists() else {};seeds='、'.join(f"{k} 得 {v['summary']['wins']} 胜" for k,v in vs.items() if k!='ensemble'); cfg=json.loads((P/'enroll_startfit.json').read_text());n=cfg['training_case_count']; models=cfg['models'];direct=vs.get('ensemble',{}).get('summary',{}).get('direct_native_audits',0)
  out.append('### 启动条件的独立开发复测\n\nR5 第 33 至 128 局共 96 个自然开局在最后一次拟合前锁定。参照 B 的冻结部署；其无医疗机分支与旧冠军逐步恒等。出现条件差异的分支必须原生复演。另为投票部署完整运行了 '+str(direct)+' 局，与选择的原生轨迹逐拍核对。\n\n| 调度或技能 | B → 候选 | 翻胜 / 丢胜 | 有医 | 无医 | 配对精确 p |\n| --- | --- | --- | --- | --- | --- |\n'+'\n'.join(rows)+f'\n\n用 R1/R3/R4 共 {n} 个开发案例拟合，在同一批独立场景上，{seeds}。[全组逐局](./R5_candidates_vs_B.json) · [按训练种子分别核验](./R5_contact_fit_confirmation.json) · [只用开发局的训练规则](./enroll_startfit.json)')
 if (P/'R5_rejected_start_examples.json').exists():
  out.append('新开发验证中的 272222115 第 1 拍，陆战队员的攻击按钮全未开放，武器已就绪、最近的敌方掠夺者相距 5.26。B 的停止指令触发了原生自动射击，改向东移动后同拍没有开火，随后 8 拍己方净失血从 42.52 升至 59.42、少开 1 枪。启动模型把“不能手动指定目标”视为可移动，把这次真实机会漏掉了。另有丢胜局局部 8 拍开火与损失几乎相同，不能全部归因于首发。[四个丢胜窗口](./R5_rejected_start_examples.json)')
 return out
