"""Second development review. Never read the 24 prospective confirmation outcomes here."""
import gzip
import json
import sys
from collections import Counter,defaultdict
from pathlib import Path

from freeze import parse_model, read, sha

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
DEST=HERE/'deploy'
PAIRS={('switch','rule_alternate_attack'),('wait','only_bound')}
def matches(row,action):
    legal=row['legal_attacks']
    if action=='wait':
        return len(legal)==1
    return row['rule_action'] in legal and row['rule_action']!=6+row['target']

def gather():
    shown=[]
    counts={}
    for split in ('discovery','validation'):
        folder=STUDY/'native'/split
        anchors={(r['scene'],r['step']):r for r in read(folder/'anchors.json')}
        paired=[json.loads(l) for l in (folder/'pairs.jsonl').read_text().splitlines()]
        shortlist=[(2,24,'switch'),(13,20,'switch'),(13,11,'wait'),(3,0,'switch')] if split=='validation' else [(7,29,'switch'),(0,0,'switch'),(8,19,'wait')]
        for action in ('wait','switch'):
            selection=[r for r in paired if r['action']==action and r['available'] and matches(anchors[r['scene'],r['step']],action)]
            labels=Counter((r['candidate']['outcome']=='win')-(r['reference']['outcome']=='win') for r in selection)
            gains=sorted({r['scene'] for r in selection if r['candidate']['outcome']=='win' and r['reference']['outcome']!='win'})
            losses=sorted({r['scene'] for r in selection if r['candidate']['outcome']!='win' and r['reference']['outcome']=='win'})
            counts[split+'_'+action]=dict(opportunities=len(selection),scenes=len({r['scene'] for r in selection}),win_gains=labels[1],win_losses=labels[-1],others=labels[0],win_gain_scenes=gains,win_loss_scenes=losses)
        for s,t,action in shortlist:
            pool=[r for r in paired if r['action']==action and r['available'] and (s==0 or r['scene']==s) and (r['step']==t if t else matches(anchors[r['scene'],r['step']],action))]
            assert pool,(split,s,t,action)
            r=pool[0]
            s,t=r['scene'],r['step']
            a=anchors[s,t]
            base=folder/f'scene-{s:03}'
            def window(name,src):
                with gzip.open(src/'trajectory.jsonl.gz','rt') as f:
                    rows=[json.loads(l) for l in f]
                end=r[name]
                anchor=rows[t-1]
                team=[v for i,v in enumerate(anchor['base_actions']) if i!=a['owner']]
                # counts here refer to the other four teammates' committed controllers;
                # for the original anchor all other teammates execute the base rule.
                assert all(x==y for i,(x,y) in enumerate(zip(anchor['base_actions'],anchor['actions'])) if i!=a['owner'])
                return dict(actions_u=[row['actions'][a['owner']] for row in rows[t-1:t+3]],own_hp4=round(end['owner_hp_ratio_t4'],3),bound_hp4=round(end['bound_hp_ratio_t4'],3)),team
            old,team=window('reference',base/'reference')
            alt,_=window('candidate',base/f'step-{t:03}'/action)
            cand_id=a['alternate_action']
            shown.append(dict(id=('D' if split=='discovery' else 'V')+f'{s}.{t}.{action}',owner=a['owner'],bound=6+a['target'],
                              legal_attack=a['legal_attacks'],rule_action=a['rule_action'],alt_action=r['candidate']['action_at_fork'],
                              own_cd=round(a['owner_cd'],2),exposure=a['exposure'],
                              allies_on_bound=team.count(6+a['target']),allies_on_alt=None if cand_id is None else team.count(cand_id),
                              matches_rule=matches(a,action),
                              immediate_outcome=r['reference']['outcome'],alternative_outcome=r['candidate']['outcome'],immediate=old,alternative=alt))
    return counts,shown

def prepare():
    counts,cases=gather()
    record=dict(counts=counts,cases=cases,first_decision_sha256=sha(HERE/'frozen.json'),
                source_sha256={split:sha(STUDY/'native'/split/'pairs.jsonl') for split in ('discovery','validation')})
    (DEST/'shown.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    compact=lambda z:json.dumps(z,separators=(',',':'),ensure_ascii=False)
    lines=['你是星际争霸 II 五对五游戏上层。上次只见8个开发开局D，保留立即打原绑定目标。之后16个新开发开局V出现了真实的失利→胜利反例。现在把D和V都视为发现数据，只允许一个候选进入额外24个未知开局的前瞻复测。一次分支仅替换同一调用的首次可接回动作；整局如果每次都应用，结果可能不同。上层不能读取事后知道的结果、编号或未来动作作触发条件。',
       '人类据这两批开发分支提出两个可拒绝的规则。switch/rule_alternate_attack：仅当原团队规则建议一个不同于原目标且合法的攻击目标时改打那个目标一次。wait/only_bound：仅当原目标是唯一合法可攻目标时停止一拍(8循环)，下一步恢复旧控制器，可能自动射击。否则保持立即攻击。可 test 其中一个或 retain。不同动作在同一开局下翻转胜负不算独立证据；V2:24与V13:20中换目标与交回规则均向同一敌人提交首步攻击。',
       '条件内完整分支统计，win_gains/损失按相对立即攻击是否多赢一局统计，others含双方均未胜：'+compact(counts),
       '下列四步轨迹附终局。id前缀D和V是不同清单。bound、rule_action、legal_attack是动作编号（6+敌方编号），1停止、2至5移动。allies_on_bound/alt指其他队友在分岔步各自向目标发出攻击命令的人数。matches_rule标出是否满足相应候选条件。hp4是行动后最多四步的血盾。']
    lines.extend(compact(c) for c in cases)
    lines.append('请据证据比较两条规则的覆盖、重复、损失及不确定性。若test，必须给唯一合法action/predicate；retain则两项null。引用一个V中立即攻击输、分支赢的真实案例，核对双方结局。仅输出JSON {"decision":"test或retain","action":"switch或wait或null","predicate":"rule_alternate_attack或only_bound或null","witness":{"id":"实际ID","immediate_outcome":"...","alternative_outcome":"..."},"reason":"一句中文","falsifier":"一句中文"}。')
    p='\n'.join(lines)+'\n'
    assert len(p.encode())<8500
    (DEST/'prompt.txt').write_text(p)
    print('Prompt bytes',len(p.encode()))

def freeze():
    cases=read(DEST/'shown.json')['cases']
    client=read(DEST/'client.json')
    response=parse_model(client)
    p=response.get('action'),response.get('predicate')
    witness=response.get('witness',{})
    correct=any(witness.get('id')==c['id'] and c['id'].startswith('V') and c['immediate_outcome']=='loss' and c['alternative_outcome']=='win'
                and all(c[k]==witness.get(k) for k in ('immediate_outcome','alternative_outcome')) for c in cases)
    valid=correct and ((response.get('decision')=='test' and p in PAIRS) or (response.get('decision')=='retain' and p==(None,None)))
    decision=response['decision'] if valid else 'retain'
    record=dict(status='frozen',decision=decision,action=p[0] if decision=='test' else None,predicate=p[1] if decision=='test' else None,
                factual_witness_verified=correct,valid=valid,model_response=response,first_round_receipt=sha(HERE/'frozen.json'),
                prompt_sha256=sha(DEST/'prompt.txt'),shown_sha256=sha(DEST/'shown.json'),response_sha256=sha(DEST/'client.json'),
                usage={k:client['usage'].get(k,0) for k in ('input_tokens','output_tokens','cache_read_input_tokens','cache_creation_input_tokens')})
    target=HERE/'followup_frozen.json'
    assert not target.exists()
    pending=HERE/'followup.pending'
    pending.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    pending.rename(target)
    print(json.dumps(record,ensure_ascii=False))

if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='freeze':freeze()
