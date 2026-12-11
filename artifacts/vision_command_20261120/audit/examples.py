"""Build compact development-only evidence for the commander's next review."""
import json
from collections import Counter
from pathlib import Path
import check


def main():
    result=check.read(check.HERE/'screen_command_D1_D2_games.json')
    by_phase={}; samples=[]; chosen={120200012,120100003}
    for g in result:
        first=g['first_difference']
        if not first: continue
        phase=first['phase']; verdict=('gained' if g['old']!='win' and g['new']=='win' else
                                     'lost' if g['old']=='win' and g['new']!='win' else 'same_win_indicator')
        by_phase.setdefault(phase,Counter())[verdict]+=1
        if g['seed'] not in chosen:continue
        frame=first['step']-1;owner=first['owner'];sample={'seed':g['seed'],'first':first,'full_game':[g['old'],g['new']],
                                                            'all_changed_steps':g['counts']['steps_action_changed'],'arms':{}}
        for arm in ['split_muster','screen_command']:
            _,trace=check.game(g['split'],arm,g['scene']); row=trace[frame]
            sample['arms'][arm]=dict(front_hp_history=[check.health(r,owner) for r in trace[max(0,frame-2):frame+1]],
                front_hp4=check.health(trace[frame+4],owner),actions=row['actions'],
                visible_threats=sorted(check.public_threats(row,owner)),
                observed_shooters=[k for k in row['allies'] if check.fired(row,trace[frame+1],k)],
                positions={k:[u[1],trace[frame+1]['allies'].get(k,[None,None])[1]] for k,u in row['allies'].items()})
        samples.append(sample)
    (check.HERE/'round1_examples.json').write_text(json.dumps(dict(first_divergence=by_phase,examples=samples),indent=2)+'\n')


if __name__=='__main__':main()
