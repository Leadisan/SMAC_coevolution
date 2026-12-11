"""Report raw outcome transitions including draws and same-anchor action alternatives."""
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

STUDY = Path(__file__).resolve().parent
def read(path):
    return json.loads(path.read_text())
def excerpt(row, anchor):
    candidate, immediate = row['candidate'], row['reference']
    return dict(scene=row['scene'],step=row['step'],owner=anchor['owner'],bound_enemy=anchor['target'],
                elapsed=anchor['elapsed'],hp=round(anchor['owner_hp_ratio'],4),
                exposure=anchor['exposure'],own_cooldown=round(anchor['owner_cd'],2),
                legal_attack_ids=anchor['legal_attacks'],team_rule=anchor['rule_action'], alternative=row['action'],
                immediate_action=immediate['action_at_fork'],alternative_action=candidate['action_at_fork'],
                immediate_outcome=immediate['outcome'],alternative_outcome=candidate['outcome'],
                owner_hp4=[round(x['owner_hp_ratio_t4'],5) for x in (immediate,candidate)],
                bound_hp4=[round(x['bound_hp_ratio_t4'],5) for x in (immediate,candidate)],
                owner_alive4=[x['owner_alive_t4'] for x in (immediate,candidate)])

def summarize(split):
    folder=STUDY/'native'/split
    scenes=read(STUDY/'scenes'/f'{split}_manifest.json')['episodes']
    anchors={(r['scene'],r['step']):r for r in read(folder/'anchors.json')}
    groups=defaultdict(list)
    for line in (folder/'pairs.jsonl').read_text().splitlines():
        row=json.loads(line)
        if row['available']:
            groups[row['action']].append(row)
    ref={s+1:read(folder/f'scene-{s+1:03}'/'reference'/'result.json')['episode']['outcome'] for s in range(len(scenes))}
    out={}
    for action,records in groups.items():
        transitions=Counter()
        example_groups=defaultdict(list)
        for r in records:
            a,b=r['reference'],r['candidate']
            assert a['outcome']==ref[r['scene']]
            transitions[a['outcome']+'->'+b['outcome']]+=1
            dh=b['owner_hp_ratio_t4']-a['owner_hp_ratio_t4']
            k=r['scene'],r['step']
            if b['outcome']=='win' and a['outcome']!='win':
                example_groups['won_only_after_branch'].append(excerpt(r,anchors[k]))
            if a['outcome']=='win' and b['outcome']!='win':
                example_groups['lost_win_after_branch'].append(excerpt(r,anchors[k]))
            if abs(dh)>=.05-1e-9:
                example_groups['hp_gain' if dh>0 else 'hp_loss'].append(excerpt(r,anchors[k]))
        out[action]=dict(paired_outcomes=transitions,examples=example_groups)
    return dict(split=split,reference_outcomes=ref,scene_support_by_reference_outcome=Counter(ref[s] for s in {k[0] for k in anchors}),
                opportunities_by_reference_outcome=Counter(ref[s] for s,_ in anchors),actions=out)

if __name__=='__main__':
    for split in ('discovery','validation'):
        result=summarize(split)
        (STUDY/f'{split}_trajectory_examples.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
        print(split,dict(Counter(result['reference_outcomes'].values())),result['opportunities_by_reference_outcome'])
        print({a:dict(v['paired_outcomes']) for a,v in result['actions'].items()})
