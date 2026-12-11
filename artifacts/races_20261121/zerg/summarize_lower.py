from analyze import *
from scenario_effect import audit
from feedback import summarize
from pathlib import Path
def write():
 nets=read(HERE/'lower_neural_fit.json');xs={};lines=['# 虫族自然残局的专项训练','每个网络只在指定的己方存活人数启动。输入是公开盘面、己方武器冷却、合法目标、队友当前预定动作和预计同靶火力。每次挑一个具有足够估计优势的合法动作替换，否则执行已冻结的全队规则。输出是动作价值估计。训练信号含同一开发开局下的相对终局胜负及可追踪的六拍换血。','| 己方人数 | 开发动作样本 | 覆盖开发开局 | 按开局留出平均绝对误差 | 常数预测误差 | 新开局配对 | 旧→新胜局 | 首次实际改令局数 |','| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
 for r in sorted(nets,key=lambda x:x['survivors']):
  k=r['survivors'];arm=f'localnet_{k}';s='devB';old='screen_snipe';stats,act=audit(s,old,arm);v=stats.get('all');res=summarize(s,old,arm);xs[k]=dict(training=r,paired=stats,changed=act,first_changes=res)
  lines.append(f"| [{k}](local_net_{k}.npz) | {r['rows']} | {r['seed_groups']} | {r['holdout_action_value_mae']:.3f} | {r['mean_only_mae']:.3f} | {v['n'] if v else 0}/16 | {(str(v['old'])+'→'+str(v['new'])) if v else '—'} | {act} |")
 lines+=['','每次留出10个开发种子用于评估动作价值误差，之后重新拟合用于部署。新开发面板场景编号112至127，总体使用整局胜负。三个模型分别与同一个完整控制器配对，各自只改变一种己方存活人数的动作。无触发也保留在16局分母中。','[训练程序](train_nets.py) · [动作与终止逻辑](local_net.py) · [训练及权重校验值](lower_neural_fit.json) · [逐模型的配对分岔证据](lower_neural_game_audit.json)']
 extra=audit('devC','screen_snipe','localnet_2',range(48))[0].get('all')
 transfer=audit('devD','screen_snipe','group_transfer',range(40))[0].get('all')
 if extra and transfer:lines+=['',f"双兵专项追加{extra['n']}组默认开发复核，旧{extra['old']}胜、新{extra['new']}胜。迁移到整队中的局部双人接战，{transfer['n']}组旧{transfer['old']}胜、新{transfer['new']}胜，挽回{transfer['gain']}、退化{transfer['loss']}。[开发对照清单](specialist_development.json)"]
 (HERE/'虫族残局神经技能.md').write_text('\n\n'.join(lines[:2])+'\n\n'+'\n'.join(lines[2:])+'\n');(HERE/'lower_neural_game_audit.json').write_text(json.dumps(xs,indent=2))
if __name__=='__main__':write()
