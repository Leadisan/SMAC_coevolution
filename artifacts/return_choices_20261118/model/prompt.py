"""Send labeled pre-action facts and actual paired native action sequences from discovery only."""
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import gzip
import json
import sys

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
NATIVE=STUDY/'native/discovery'
sys.path.insert(0,str(STUDY/'analysis'))
from menu import PREDICATES, matches
from freeze import read, sha

@lru_cache(maxsize=None)
def rows(path):
    with gzip.open(path/'trajectory.jsonl.gz','rt') as stream:
        return [json.loads(line) for line in stream]

def branch_info(folder, step, owner, metrics):
    window=rows(folder)[step-1:step+3]
    return dict(actions_u=[r['actions'][owner] for r in window],
                hp4=round(metrics['owner_hp_ratio_t4'],3),bound_hp4=round(metrics['bound_hp_ratio_t4'],3),
                end_at_fork=metrics['option_end_at_fork'])

def case_record(pair, anchor):
    scene,step,choice=pair['scene'],pair['step'],pair['action']
    base=NATIVE/f'scene-{scene:03}'
    owner=anchor['owner']
    return dict(id=f'D{scene}.{step}.{choice}',owner=f'u{owner}',target=f"e{anchor['target']}",
                alt=choice,state=dict(cd=round(anchor['owner_cd'],2),hp=round(anchor['owner_hp_ratio'],3),exposure=anchor['exposure'],
                    legal_attack_ids=anchor['legal_attacks'],rule_id=anchor['rule_action'],bound_id=6+anchor['target']),
                immediate_outcome=pair['reference']['outcome'],alternative_outcome=pair['candidate']['outcome'],
                immediate=branch_info(base/'reference',step,owner,pair['reference']),
                alternative=branch_info(base/f'step-{step:03}'/choice,step,owner,pair['candidate']))

def main():
    cards=read(STUDY/'analysis/discovery_cards.json')
    anchors={(r['scene'],r['step']):r for r in read(NATIVE/'anchors.json')}
    pairs=[json.loads(line) for line in (NATIVE/'pairs.jsonl').read_text().splitlines()]
    supported=[p for p in pairs if p['available']]
    group_counts={}
    for action in ('wait','switch','handoff'):
        group=[p for p in supported if p['action']==action]
        by=defaultdict(list)
        for p in group:
            by[p['scene']].append(p)
        outcome=lambda p:(p['candidate']['outcome']=='win')-(p['reference']['outcome']=='win')
        deltas=[outcome(p) for p in group]
        scene_deltas=[sum(map(outcome,items)) for items in by.values()]
        group_counts[action]=dict(available=len(group),unavailable=len(anchors)-len(group),
            same_first=sum(p['candidate']['action_at_fork']==p['reference']['action_at_fork'] for p in group),
            gain=len([x for x in deltas if x>0]),loss=len([x for x in deltas if x<0]),tie=deltas.count(0),
            net_win_gain_scenes=sum(x>0 for x in scene_deltas),net_win_loss_scenes=sum(x<0 for x in scene_deltas))
    for action, values in group_counts.items():
        verified=cards['actions'][action]
        assert values['available']==verified['available_calls'] and values['gain']==verified['terminal_call_gains'] and values['loss']==verified['terminal_call_losses']
        values.update(local_hp_gain_calls=verified['local_ownerhp_gain5'],local_hp_loss_calls=verified['local_ownerhp_loss5'],
                      local_hp_gain_scenes=verified['ownerhp_gain5_scenes'],local_hp_loss_scenes=verified['ownerhp_loss5_scenes'],
                      identical_full_games=verified['identical_full_actions'])
    qualified=[]
    for candidate in cards['candidates']:
        qualified.append({k:candidate[k] for k in ('action','predicate','support')})
    view=[]
    selected=set()
    def hp(p):return p['candidate']['owner_hp_ratio_t4']-p['reference']['owner_hp_ratio_t4']
    def firstdiff(p):return p['candidate']['action_at_fork']!=p['reference']['action_at_fork']
    def select(pred,ordering=None):
        candidates=[p for p in supported if (p['scene'],p['step'],p['action']) not in selected and pred(p)]
        if not candidates:return
        if ordering:candidates.sort(key=ordering)
        p=candidates[0]
        selected.add((p['scene'],p['step'],p['action']))
        view.append(case_record(p,anchors[p['scene'],p['step']]))
    for wanted in (1,-1):
        select(lambda p:outcome(p)==wanted,lambda p:(not firstdiff(p),p['scene'],p['step']))
    if qualified:
        q=qualified[0]
        select(lambda p:p['action']==q['action'] and matches(q['predicate'],anchors[p['scene'],p['step']]) and (outcome(p)>0 or hp(p)>=.05))
    select(lambda p:firstdiff(p) and hp(p)>=.05,lambda p:(-hp(p),p['scene'],p['step']))
    select(lambda p:firstdiff(p) and hp(p)<=-.05,lambda p:(hp(p),p['scene'],p['step']))
    for alt in ('wait','switch','handoff'):
        if not any(v['alt']==alt for v in view):
            select(lambda p:p['action']==alt and firstdiff(p),lambda p:(-abs(hp(p)),p['scene'],p['step']))
    if not any(not firstdiff(p) for p in supported if (p['scene'],p['step'],p['action']) in selected):
        select(lambda p:not firstdiff(p) and outcome(p)==0 and hp(p)==0)
    bundle=dict(split='discovery',scenes=8,anchors=len(anchors),supported_scene_count=len({scene for scene,step in anchors}),
                actions=group_counts,qualified=qualified,cases=view,analysis_cards_sha256=sha(STUDY/'analysis/discovery_cards.json'))
    output=HERE/'improve'
    (output/'shown.json').write_text(json.dumps(bundle,ensure_ascii=False,indent=2)+'\n')
    compact=lambda x:json.dumps(x,separators=(',',':'),ensure_ascii=False)
    sections=['你是星际争霸 II 五对五游戏的上层指挥。用下面的真实开发局配对轨迹审查追猎者移动后何时不该立即打原目标。P1冻结同一走位器、角色、目标与四步技能时限。每个调用首次出现原目标合法可攻、武器冷却≤8的机会时，从同一开局、相同前缀和控制器记忆重演。每个分支只改这一次调用，均打到整局结束。',
       'wait=停止一个决策（8游戏循环，可能自动开火），随后恢复原策略；switch=只换一次合法目标，优先采用队伍规则建议的其他目标，否则选最近的合法备选；handoff=让真实队伍规则控制该单位直到当前调用结束。端点HP/胜负是事后标签，部署只能用菜单内的行动前事实。',
       f"8个配对开局，{bundle['supported_scene_count']}个有机会，共{len(anchors)}个机会。下列gain/loss/tie按分支的终局相对立即攻击计数；同一局多个分支不能当多个独立开局："+compact(group_counts),
       '案例ID为D局号.步号.替代动作；actions_u为固定追猎者在分岔后连续最多4个决策的实际动作，1停止、2至5移动、6+敌方编号为攻击。hp和hp4是有效血盾比例，bound_hp4是原目标四步后的比例。双方都可能在停止后自动攻击。']
    sections.extend(compact(v) for v in view)
    sections+=['按预先约定的重复标准，必须至少两个不同发现局出现净增胜且没有净失胜局，或至少两局有≥5个百分点的四步平均血盾改善，没有对称的血盾受损局且无净失胜局。穷举三个动作与六个单一可观察条件（全部、冷却>0、血盾≤40%、至少两敌覆盖、多个合法目标、规则动作不同）。符合标准的选项 action/predicate/support：'+compact(qualified),
        '你可从这些选项中选一个用于新开发局验证，或保留立即攻击。如果没有符合项，必须 retain。清楚说明单个有益案例或无机会区域。只生成 JSON，decision 为 test 或 retain，action/predicate 仅 test 填具体字符串，retain 填 null。witness 必须从所见真实案例引用一个 ID 和该对准确的两侧终局字符串。reason/falsifier 各一句中文。结构 {"decision":"retain","action":null,"predicate":null,"witness":{"id":"实际ID","immediate_outcome":"...","alternative_outcome":"..."},"reason":"...","falsifier":"..."}。']
    prompt='\n'.join(sections)+'\n'
    print('prompt UTF-8 bytes',len(prompt.encode()),'cases',len(view),'qualified',len(qualified))
    assert len(prompt.encode())<8500
    (output/'prompt.txt').write_text(prompt)
if __name__=='__main__':
    main()
