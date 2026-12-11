"""Public pre-commitment features and small, named predicates for a complete three-step game option."""
def allows(rule, step, cooldown, legal, threats):
    kind, value=rule
    if kind=='never':return False
    if kind=='always':return True
    if kind=='opening':return step<=value
    if kind=='cooling':return not legal or cooldown>value
    if kind=='multiple':return threats>=value
    if kind=='opening_or_cooling':return step<=2 or not legal or cooldown>value
    if kind=='opening_or_pressure':return step<=2 or threats>=value
    if kind=='early_and_cooling':return step<=value and (not legal or cooldown>8)
    raise ValueError(kind)

RULES=[('never',0),('always',0),*[('opening',k) for k in [1,2,6,12]],*[('cooling',k) for k in [4,8,12]],*[('multiple',k) for k in [2,3,4]],*[('opening_or_cooling',k) for k in [4,8,12]],*[('opening_or_pressure',k) for k in [2,3,4]],*[('early_and_cooling',k) for k in [6,12,24]]]
