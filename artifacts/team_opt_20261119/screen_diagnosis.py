"""Inspect only earlier developmental Colossus games for formation hypotheses."""
from collections import Counter
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'team_tactics_20261119/eval/games/dev/split_muster'


def evidence(folder):
    receipt=json.loads((folder/'completion.json').read_text())
    output=folder/str(receipt['attempt'])
    result=json.loads((output/'result.json').read_text())['episode']
    with gzip.open(output/'trace.jsonl.gz','rt') as stream:
        trace=[json.loads(line) for line in stream]
    opening=trace[0]
    names={4:'colossus',73:'zealot',74:'stalker'}
    ids={k:u[0] for k,u in opening['allies'].items()}
    giants=[k for k,kind in ids.items() if kind==4]
    if not giants or opening['tactic']['controller']!='muster_contact':
        return None
    first_loss=None
    resets=[]
    multiple_hits=[]
    consecutive_pairs = list(zip(trace,trace[1:]))
    for left,right in consecutive_pairs:
        # Trace rows are pre-action. Disappearance of a friendly agent from the next
        # snapshot means the agent died; all earlier development cases see a loss.
        lost=set(left['allies'])-set(right['allies'])
        if lost and first_loss is None:
            first_loss={'decision':left['step'],'roles':sorted(names[ids[k]] for k in lost)}
        for key in giants:
            if key not in left['allies'] or key not in right['allies']:
                continue
            i=int(key[1:]); cd=left['allies'][key][4]; post=right['allies'][key][4]
            if left['actions'][i]>=6 and left['native'][i]=='accepted' and cd<=8 and post>max(0,cd-8)+.5:
                resets.append(left['step'])
        if not any(e[0]==4 for e in left['visible_enemies'].values()):
            continue
        substantial=[]
        for key,old in left['allies'].items():
            health_before=old[2]+old[3]
            new=right['allies'].get(key)
            health_after=new[2]+new[3] if new else 0.
            if health_before-health_after>=8:
                substantial.append(key)
        if len(substantial)>=2:
            multiple_hits.append(left['step'])
    return dict(seed=result['sc2_seed'],outcome=result['outcome'],giants=len(giants),first_loss=first_loss,
                first_accepted_giant_command_with_reset=min(resets,default=None),
                team_multiple_losses_8hp_shield_with_visible_enemy_giant=multiple_hits)


def main():
    rows=[row for p in sorted(OLD.iterdir()) if (row:=evidence(p)) is not None]
    stats={}
    for outcome in sorted({r['outcome'] for r in rows}):
        part=[r for r in rows if r['outcome']==outcome]
        killed=Counter(kind for r in part for kind in r['first_loss']['roles'])
        stats[outcome]=dict(games=len(part),first_ally_losses_by_role=dict(killed),
            games_with_simultaneous_hp_drop=sum(bool(r['team_multiple_losses_8hp_shield_with_visible_enemy_giant']) for r in part),
            first_ally_loss_by_giant_first_attack=sum(r['first_accepted_giant_command_with_reset'] is None or
                r['first_accepted_giant_command_with_reset']>r['first_loss']['decision'] for r in part))
    doc={'source':'prior 64 development games; 16 scattered starts with allied Colossi',
         'definition':'First friendly disappearance from postdecision team-visible roster. Friendly cooldown reset after an accepted attack command is a firing proxy. Co-occurring >=8 blood+shield losses in one step under visibility of enemy Colossus do not attribute damage to that unit.',
         'by_outcome':stats,'scenes':rows}
    (HERE/'screen_dev_diagnosis.json').write_text(json.dumps(doc,indent=2)+'\n')
    print(stats)


if __name__=='__main__':
    main()
