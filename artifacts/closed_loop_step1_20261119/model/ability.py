"""Build blinded, health-stratified capability cards from original development trajectories."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys

from review import HERE, read, sha, model_response, write

STUDY=HERE.parent
EVAL=STUDY/'evaluation'
SEEDS=(171,172,173)

def game(split,arm,scene):
    folder=EVAL/'games'/split/arm/f'scene-{scene:03d}'
    done=read(folder/'completed.json')
    run=folder/f"attempt-{done['attempt']}"
    p=run/'result.json'
    assert sha(p)==done['result_sha256']
    endpoint=read(p)
    traj=run/'trajectory.jsonl.gz'
    assert sha(traj)==endpoint['trajectory_sha256'] and endpoint['episode']['complete']
    with gzip.open(traj,'rt') as f:
        rows=[json.loads(l) for l in f]
    assert len(rows)==endpoint['steps']
    return rows,endpoint['episode']['outcome']

def score_call(call,rows):
    start=call[0]
    owner=start['owner']
    count=Counter(calls=1)
    assert len({(r['owner'],r['target'],r['invocation']) for r in call})==1
    end=rows[min(start['step']+2,len(rows)-1)]
    count['hp4_loss']=start['owner_hp_before']-end['ally_hp_after'][owner]
    count['dead4']=end['ally_hp_after'][owner]==0
    accepted=[r for r in call if r['route'] and r['route']['move_accepted']]
    count['cold_moved']=bool(accepted)
    possible=[r for r in call if r['return_eligible']]
    count['can_return']=bool(possible)
    ret=any(r['bound_attack_reset'] and r['native_submissions'][owner]=='accepted' for r in possible)
    count['returned']=ret
    first=next((r for r in call if r['route_eligible']),None)
    if first is not None:
        route=first['route']
        assert route['has_lower_route'] and not first['phase_prior_accepted_move']
        count['opp']=1
        count['known']=route['same_roster_observed_lower'] is not None
        count['direction']=route['lower_move_accepted']
        count['displaced']=bool(route['move_accepted'] and route['displaced'])
        physical=bool(count['displaced'] and route['same_roster_observed_lower'] is True)
        count['physical']=physical
        count['physical_plus_return']=physical and ret
        count['opp_plus_return']=ret
    return count,first

def score_game(rows):
    calls=defaultdict(list)
    for r in rows:
        if r['owner'] is not None:calls[r['invocation']].append(r)
    grouped={'injured':Counter(),'healthy':Counter()}
    examples=[]
    for invocation,call in calls.items():
        band='injured' if call[0]['owner_hp_before']<=.8 else 'healthy'
        count,first=score_call(call,rows)
        grouped[band].update(count)
        if first and band=='healthy':
            route=first['route']
            examples.append(dict(step=first['step'],unit='u'+str(first['owner']),target='e'+str(first['target']),
                invocation=invocation,start_hp_pct=round(100*call[0]['owner_hp_before']),
                exposure_before=route['standing_exposure'],improving_dirs=first['route_lower_moves'],
                chosen=first['owner_action'],observed_after=route['same_roster_observed_exposure'],
                displaced=route['displaced'],explicit_return=bool(count['returned'])))
    return grouped,examples

def percent(n,d):
    return round(n*100/d) if d else None

def make_feedback(kind,phase):
    folder=HERE/phase
    seeds=(172,) if kind=='parent' else SEEDS
    by={b:Counter() for b in ('injured','healthy')}
    support={b:set() for b in by}
    case=None
    for s in range(1,9):
        for seed in seeds:
            rows,_=game('development',f'old_{kind}_{seed}',s)
            grouped,examples=score_game(rows)
            if case is None and examples:
                case={'dev_scene':s,**examples[0]}
            for band,c in grouped.items():
                by[band].update(c)
                if c['opp']:support[band].add(s)
    card={}
    for band,c in by.items():
        card[band]=dict(supporting_scenes_of_8=len(support[band]),first_route_opps_per_scene=round(c['opp']/len(seeds)/8,2),
            direction_correct_pct=percent(c['direction'],c['opp']),endpoint_known_pct=percent(c['known'],c['opp']),
            physically_lower_pct=percent(c['physical'],c['opp']),lower_and_return_pct=percent(c['physical_plus_return'],c['opp']),
            eligible_return_after_moving_pct=percent(c['can_return'],c['cold_moved']),
            explicit_return_given_eligible_pct=percent(c['returned'],c['can_return']),
            mean_four_step_hp_loss_points=round(c['hp4_loss']*100/c['calls'],2) if c['calls'] else None)
    write(folder/'capability.json',dict(split='development',source_gate='old',card=card,first_healthy_example=case))
    compact=lambda d:json.dumps(d,ensure_ascii=False,separators=(',',':'))
    lines=['DEPLOY。你是神族五对五游戏的上层。为随附匿名执行器选择一个可执行的启动计划，目标是完整对局获胜。P1 仅在追猎者有效血盾≤80%时允许启动；P0 也允许健康追猎者。触发均需冷却>8且有合法攻击目标，技能最多4步，首次冷却移动后原目标可攻就立即攻击。增加健康调用可能提前抢占另一个伤员的调用。当前默认P1，允许保留。',
           '历史开发轨迹纠错：早先的18/38指选中预测改善方向，实际位移且可见敌人不变并观察到覆盖数下降的是15/38。历史14个有漏选场景逐个只替换一次方向，可比较的11个端点中10次暴露更低、1次更高，14组整局胜负相同。例如V15第15步改走预测较好方向，真实暴露由原动作后1变成3。不能把预计方向和整局收益等同。',
           '当前能力卡来自8个新开发局的P0轨迹，以每次调用开始时的有效血盾分层。方向正确、端点已知、实际降低暴露并位移、实际降低且后来接回，四项百分比的分母均是调用内首次有改善路线的机会，未知端点只计入分母。还给出移动后同次调用可接回的比例、可接回中提交原目标攻击且观察到冷却重置的比例、调用起始至4步后平均损失的血盾百分点。百分比已取整。没有整局胜负标签；小样本允许不改计划。',
           '能力描述：'+compact(card),'健康启动时的一个按时间选取的记录：'+compact(case),
           '只回复JSON：{"plan":"P0或P1","witness":{"healthy_supporting_scenes":整数,"healthy_physically_lower_pct":整数或null},"reason":"一句中文","falsifier":"什么整局结果会否定该选择"}。引用healthy分层的两个命名字段并核对，禁止编造胜率。']
    (folder/'prompt.txt').write_text('\n'.join(lines)+'\n')

def freeze():
    decisions={}
    for phase in ('old_card','new_card'):
        folder=HERE/phase
        answer,usage=model_response(folder)
        high=read(folder/'capability.json')['card']['healthy']
        expected={'healthy_supporting_scenes':high['supporting_scenes_of_8'],'healthy_physically_lower_pct':high['physically_lower_pct']}
        valid=answer.get('witness')==expected and answer.get('plan') in ('P0','P1')
        decisions[phase]=dict(valid=valid,expected=expected,proposal=answer,plan=answer['plan'] if valid else 'P1',
            usage=usage,card_sha256=sha(folder/'capability.json'),prompt_sha256=sha(folder/'prompt.txt'),response_sha256=sha(folder/'client.json'))
    write(HERE/'deploy/frozen.json',dict(status='frozen',descriptions=decisions,development_only=True,
        design='Equal independent contexts; only the anonymous numerical card and its trace example differ.',
        fallback='original P1 if cited figures or plan invalid',old_plan=decisions['old_card']['plan'],new_plan=decisions['new_card']['plan']))
    print(json.dumps(decisions,ensure_ascii=False))
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='old':make_feedback('parent','old_card')
    elif mode=='new':make_feedback('revised','new_card')
    elif mode=='freeze':freeze()
    else:raise ValueError(mode)
