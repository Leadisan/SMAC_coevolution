"""One-decision Stalker route evidence from the same team-visible payload the controller saw."""
from importlib.util import module_from_spec, spec_from_file_location
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'artifacts/cover_feedback_v2_20261118/analysis/audit.py'
spec = spec_from_file_location('phase_prior_route_audit', SOURCE)
prior = module_from_spec(spec)
spec.loader.exec_module(prior)


def route_decision(before, after, row):
    """Score legal endpoints on the fixed visible roster at t. Preserve missing outcomes."""
    owner = row['owner']
    if owner is None or row['owner_cd'] <= 8:
        return None
    actor = f'u{owner}'
    start = before['state']
    end = after['state']
    unit = start['allies'][actor]
    successor = end['allies'][actor]
    assert unit['unit_type_id'] == 74 and unit['alive'] and unit['tag'] == successor['tag']
    legal, stand, projected, lower, has_lower = prior.opportunities(before, actor)
    assert legal == [a for a in range(2, 6) if row['masks'][owner][a]]
    action = row['actions'][owner]
    accepted = action in legal and row['native_submissions'][owner] == 'accepted'
    alive = bool(successor['alive'])
    pre_roster = sorted(str(e['tag']) for e in start['visible_enemies'].values())
    post_roster = sorted(str(e['tag']) for e in end['visible_enemies'].values())
    same_roster = pre_roster == post_roster
    dist = math.dist(unit['position'], successor['position']) if alive else None
    observed = prior.count_exposure(end, actor) if same_roster and alive else None
    observed_lower = observed < stand if observed is not None and stand is not None else None
    return dict(legal_moves=legal, standing_exposure=stand, projected_exposure=projected,
                lower_moves=lower, has_lower_route=has_lower, move_accepted=accepted,
                lower_move_accepted=accepted and action in lower, owner_alive=alive,
                displacement=dist, displaced=dist > 0 if alive else None,
                same_visible_roster=same_roster, same_roster_observed_exposure=observed,
                same_roster_observed_lower=observed_lower)
