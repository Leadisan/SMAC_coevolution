"""Decision-time conditions for a single replacement of the immediate bound attack."""
ACTIONS = ('wait', 'switch', 'handoff')
PREDICATES = {
    'always': 'All available opportunities',
    'weapon_still_cooling': 'Pre-action weapon cooldown > 0 loops (all anchors have cooldown <=8)',
    'owner_hp_le_40pct': 'Owner effective health including shield divided by maximum <=0.4',
    'exposed_to_two_or_more': 'Pre-action known visible enemies covering owner >=2; missing excluded',
    'multiple_legal_targets': 'At least two legal attack actions, including the bound target',
    'rule_would_change_action': 'Frozen teammate-rule proposal for owner differs from attack on bound target',
}
def matches(condition, anchor):
    if condition == 'always':
        return True
    if condition == 'weapon_still_cooling':
        return anchor['owner_cd'] > 0
    if condition == 'owner_hp_le_40pct':
        return anchor['owner_hp_ratio'] <= .4
    if condition == 'exposed_to_two_or_more':
        return anchor['exposure'] is not None and anchor['exposure'] >= 2
    if condition == 'multiple_legal_targets':
        return len(anchor['legal_attacks']) >= 2
    if condition == 'rule_would_change_action':
        return anchor['rule_action'] != 6 + anchor['target']
    raise KeyError(condition)
