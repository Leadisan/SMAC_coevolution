"""Native development diagnostics for the combined game controller."""
from collections import Counter
import json
from pathlib import Path
from formation_audit import native

HERE=Path(__file__).resolve().parent
def main():
    counts=Counter()
    contrasts={a:Counter() for a in ('split_muster','guarded_spacing','beam_targets')}
    per_game=[]
    for split in ('D1','D2'):
        for i in range(1,65):
            final,rows=native(split,'battle_team',i)
            mechanisms=Counter()
            for r in rows:
                t=r['tactic']
                if t['guard']:
                    assert not t['retargets']
                    mechanisms['guard']+=1
                mechanisms['spacing']+=bool(t['beam_changed'])
                mechanisms['target']+=bool(t['retargets'])
                if t['retargets']:
                    assert all(int(m['actor'][1:]) not in t['beam_changed'] for m in t['retargets'])
                if t['beam_changed'] and t['retargets']:mechanisms['same_frame_different_actors']+=1
            for k,v in mechanisms.items():
                if v>0:counts[k+'_scenes']+=1
                counts[k+'_frames']+=v
            if mechanisms['guard'] and mechanisms['spacing'] and mechanisms['target']:counts['all_three_in_game']+=1
            outcomes={}
            for arm in contrasts:
                ep,pr=native(split,arm,i)
                assert ep['initial_state_sha256']==final['initial_state_sha256']
                outcomes[arm]=ep['outcome']
                d=int(final['outcome']=='win')-int(ep['outcome']=='win')
                contrasts[arm]['gain']+=d>0;contrasts[arm]['loss']+=d<0
                first=next((x['step'] for x,y in zip(rows,pr) if x['actions']!=y['actions']),None)
                if first is None:assert len(pr)==len(rows) and ep['outcome']==final['outcome']
                contrasts[arm]['different_games']+=first is not None
            per_game.append({'seed':final['sc2_seed'],'base_outcomes':outcomes,'battle':final['outcome'],'events':mechanisms})
    (HERE/'battle_team_dev_audit.json').write_text(json.dumps({'scenes':128,'events':counts,'paired':contrasts,'games':per_game},indent=2)+'\n')
    print(counts,contrasts)
if __name__=='__main__':main()
