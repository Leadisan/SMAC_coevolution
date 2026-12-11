"""Native TeamMatch-compatible retrieval of original Protoss deployment or one frozen experimental group option."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'artifacts/team_tactics_20261119'))
from split_muster import TeamPolicy
from group_policy import GroupSkill
from guarded_relay import GuardedRelay

def existing_group_deployment():
    """Fresh per game. Pass the ordinary P0/K1 five proposed actions to act()."""
    return TeamPolicy('split_muster')

def experimental_option(size,kind):
    """Apply option.act(payload, original_orders) after the original team policy."""
    if size not in (2,3,4,5):
        raise ValueError('size must be 2, 3, 4, or 5')
    if kind=='guarded' and size==2:
        return GuardedRelay(size,'guarded')
    if kind in ('focus','relay') or (kind=='draw' and size>=3):
        return GroupSkill(size,kind)
    if kind=='frozen_tree':
        import json
        cfg=json.loads((HERE/f'tree_{size}.json').read_text())
        return GroupSkill(size,cfg['tree'])
    raise ValueError((size,kind))
