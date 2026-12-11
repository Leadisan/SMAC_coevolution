"""Compare first changes of giant target, using only native development trajectories."""
from collections import Counter
import json
from pathlib import Path

from formation_audit import native

HERE=Path(__file__).resolve().parent


def damage(rows, idx, eid):
    if idx+1>=len(rows):
        return None
    unit=rows[idx]['visible_enemies'].get(eid)
    later=rows[idx+1]['visible_enemies'].get(eid)
    if unit is None or later is None:
        return None
    return (unit[2]+unit[3])-(later[2]+later[3])


def reset(rows,idx,actor):
    if idx+1>=len(rows):
        return None
    u=rows[idx]['allies'][actor];v=rows[idx+1]['allies'].get(actor)
    if v is None:
        return None
    return v[4]>max(0.,u[4]-8.)+.5


def main():
    counts=Counter()
    secondaries=Counter()
    examples=[]
    for split in ('D1','D2'):
        for scene in range(1,65):
            b,br=native(split,'split_muster',scene)
            c,cr=native(split,'beam_targets',scene)
            assert b['initial_state_sha256']==c['initial_state_sha256']
            first=None
            for i,(x,y) in enumerate(zip(br,cr)):
                assert x['before']==y['before'] and x['masks']==y['masks']
                if x['actions']!=y['actions']:
                    first=i
                    break
            if first is None:
                assert len(br)==len(cr) and b['outcome']==c['outcome']
                continue
            counts['diverged_games']+=1
            counts['gained']+=c['outcome']=='win' and b['outcome']!='win'
            counts['lost']+=c['outcome']!='win' and b['outcome']=='win'
            x,y=br[first],cr[first]
            changes=y['tactic']['retargets']
            counts['retargeted_giants_at_first_difference']+=len(changes)
            others=set()
            for i,(oa,na) in enumerate(zip(x['actions'],y['actions'])):
                if oa==na:
                    if oa>=6:others.add('e'+str(oa-6))
                    continue
                assert oa>=6 and na>=6 and x['allies'][f'u{i}'][0]==4
                assert x['masks'][i][na] and x['masks'][i][oa] and x['allies'][f'u{i}'][4]<=8
            potential=set()
            primaries=set()
            for change in changes:
                a=change['actor']; primaries.update((change['from'],change['to']))
                potential.update(change['possible_secondary'])
                ra=reset(br,first,a);rb=reset(cr,first,a)
                counts[f'reset_original_{ra}_candidate_{rb}']+=1
            effects=[]
            for e in potential:
                if e in primaries:continue
                old=damage(br,first,e);new=damage(cr,first,e)
                if old is None or new is None:
                    secondaries['unclear_next_visibility']+=1
                    continue
                if e in others:
                    secondaries['also_targeted_by_other_current_ally']+=1
                    continue
                d=new-old
                outcome='more' if d>.01 else 'less' if d<-.01 else 'same'
                secondaries[outcome]+=1
                effects.append({'secondary':e,'previous_action_hp_drop':old,'changed_action_hp_drop':new})
            examples.append(dict(split=split,scene=scene,seed=b['sc2_seed'],step=first+1,
                                 before=b['outcome'],candidate=c['outcome'],changes=changes,other_visible_hp=effects))
    data={'scenes':128,'counts':dict(counts),'candidate_secondary_once_per_first_difference':dict(secondaries),
          'limits':'Current visible roster only; excludes candidate and original direct targets and concurrent same-target allied orders. HP changes may have occurred due to orders in earlier frames or other concurrent area damage. Cooldown reset does not identify beam victims. Multiple changes and subsequent orders can affect terminal results.',
          'games':examples}
    (HERE/'beam_target_dev_audit.json').write_text(json.dumps(data,indent=2)+'\n')
    print(data['counts'],data['candidate_secondary_once_per_first_difference'])
if __name__=='__main__':main()
