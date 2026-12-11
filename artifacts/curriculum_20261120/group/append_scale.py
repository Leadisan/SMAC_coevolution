"""Attach the pre-frozen 300-game replication and explicit mechanical contract to the report."""
from native_groups import HERE,read
def run():
    r=read(HERE/'scale_4.json'); d=r['summary']; z=d['local_delta_means']; end=read(HERE/'relay2fresh_roles.json');a=read(HERE/'relay2dev_roles.json')
    assert d['n']==300 and end['confirmed_replacement_fired']==end['moving_games']
    status='胜率方向在独立300局达到预定显著水平' if d['gains']>d['losses'] and d['exact_one_sided']<.05 else '整局胜率改善未达到独立300局的预定判据'
    qualified=d['gains']>d['losses'] and d['exact_one_sided']<.05 and z['net']>0
    extra=['','## 四人冻结树的另300对独立复核','',
      f"初次48对中四人生还阶段救回4胜、丢1胜，因分歧局少，未用该批重新选择阈值。另一套300个新场景在查看结果前冻结原规则、四人树、同一单兵收尾和胜率门槛。原部署{d['base_wins']}/300，冻结四人树{d['candidate_wins']}/300。救回{d['gains']}胜、丢{d['losses']}胜，配对胜率差{100*(d['gains']-d['losses'])/300:+.2f}个百分点，按场景重采样95%区间{r['win_delta_95_paired_bootstrap_pp']}，单侧精确p={d['exact_one_sided']:.4f}。{status}。",'',
      f"300局中{d['triggered']}局有合法窗口、{d['changed']}局实际改动提交给游戏的动作。触发局中，平均敌损变化{z['given']:+.2f}，己损变化{z['taken']:+.2f}，净换血差{z['net']:+.2f}，重采样95%区间{r['exchange_delta_95_conditional']}。"+('两个准入条件均满足。' if qualified else '未同时达到原定的胜率和短窗净换血门槛，保持原部署。'),'',
      f"GLM修订的双人接替，在实际换位的开发{a['moving_games']}局及独立{end['moving_games']}局中，接替者每局均对固定主目标确认过真实射击。独立整局胜率没有获益。",'',
      '可直接调用的原部署能力、双人/多人真实开火分母及候选实例化接口见[技能清单](SKILLS_ZH.md)。[300对原生记录及区间](scale_4.json) · [冻结选拔声明](scale_family.json)。']
    p=HERE/'RESULTS_ZH.md'
    s=p.read_text().split('\n## 四人冻结树的另300对独立复核')[0]
    p.write_text(s.rstrip()+'\n'+'\n'.join(extra)+'\n')
if __name__=='__main__':run()
