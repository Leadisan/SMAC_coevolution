"""Separate observed weapon cycling, including auto-fire, from explicit bound-target choice."""
from collections import Counter
import json
from pathlib import Path
import sys
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'model'))
from development_feedback import read_game, SEEDS
for split,n in (('development',8),('fresh',16)):
    out={}
    for policy in ('control','revised'):
        x=Counter()
        for seed in SEEDS:
            for scene in range(1,n+1):
                parent,_=read_game(split,'injured_parent_172',scene)
                child,_=read_game(split,f'injured_{policy}_{seed}',scene)
                for a,b in zip(parent,child):
                    assert a['before_sha256']==b['before_sha256'] and a['phase_eligible']==b['phase_eligible']
                    if not a['phase_eligible']:
                        assert a['actions']==b['actions']
                        continue
                    assert a['parent_hidden_after_sha256']==b['parent_hidden_after_sha256']
                    x['matched_steps']+=1
                    x['parent_reset']+=a['cooldown_reset'] is True
                    x['child_reset']+=b['cooldown_reset'] is True
                    x['parent_reset_unknown']+=a['cooldown_reset'] is None
                    x['child_reset_unknown']+=b['cooldown_reset'] is None
                    x['new_reset_vs_no_reset']+=a['cooldown_reset'] is False and b['cooldown_reset'] is True
                    x['lost_reset_vs_reset']+=a['cooldown_reset'] is True and b['cooldown_reset'] is False
                    if a['owner_action']!=b['owner_action'] and b['bound_attack_reset']:
                        x['child_bound_reset_changed_action']+=1
                        x['both_reset_despite_changed_action']+=a['cooldown_reset'] is True
                    break
        out[policy]=dict(x)
    (root/'analysis'/f'{split}_matched_reset.json').write_text(json.dumps(out,indent=2)+'\n')
    print(split,out)
