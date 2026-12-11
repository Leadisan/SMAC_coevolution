"""Descriptive target/team and raw terminal tradeoffs; they never select a rule."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
THRESH=.05-1e-9

def outcome_table(rows):
    change=Counter()
    per_scene=defaultdict(list)
    for row in rows:
        pre=row['reference']['outcome']
        post=row['candidate']['outcome']
        change[f'{pre}_to_{post}']+=1
        per_scene[row['scene']].append(int(post=='win')-int(pre=='win'))
    return dict(outcomes=change,compatible_baseline_win_scenes=sorted({r['scene'] for r in rows if r['reference']['outcome']=='win'}),
        compatible_baseline_nonwin_scenes=sorted({r['scene'] for r in rows if r['reference']['outcome']!='win'}),
        scene_net_win={s:statistics.mean(v) for s,v in sorted(per_scene.items())})

def local(rows,key,direction):
    byscene=defaultdict(list)
    point_count=Counter()
    example=None
    for row in rows:
        delta=direction*(row['candidate'][key]-row['reference'][key])
        byscene[row['scene']].append(delta)
        point_count['gains_at_least_5pp']+=delta>=THRESH
        point_count['losses_at_least_5pp']+=delta<=-THRESH
        if example is None or delta>example['delta']:
            example=dict(scene=row['scene'],step=row['step'],delta=delta,base=row['reference'][key],branch=row['candidate'][key],
                base_outcome=row['reference']['outcome'],branch_outcome=row['candidate']['outcome'])
    scene_mean={s:statistics.mean(v) for s,v in byscene.items()}
    return dict(calls=point_count,mean_of_scene_means=statistics.mean(scene_mean.values()) if scene_mean else None,
        gains_5pp_scenes=[s for s,v in sorted(scene_mean.items()) if v>=THRESH],losses_5pp_scenes=[s for s,v in sorted(scene_mean.items()) if v<=-THRESH],
        largest=example)

def main(split):
    rows=[json.loads(l) for l in (ROOT/'native'/split/'pairs.jsonl').read_text().splitlines()]
    out={}
    for label in ('wait','switch','handoff'):
        rs=[r for r in rows if r['action']==label and r['available']]
        out[label]=dict(**outcome_table(rs),four_step=dict(
            ally_team_more_hp=local(rs,'team_hp_ratio_t4',1),enemy_team_less_hp=local(rs,'enemy_team_hp_ratio_t4',-1),
            bound_target_less_hp=local(rs,'bound_hp_ratio_t4',-1)))
    (ROOT/'analysis'/f'{split}_secondary.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__': main(sys.argv[1])
