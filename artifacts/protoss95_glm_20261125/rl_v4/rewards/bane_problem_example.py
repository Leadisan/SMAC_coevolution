# Pending experimental problem-level reward; not an optimal or admitted skill.
# Cooldown resets are firing proxies and simultaneous HP drops are not proof
# that Baneling splash caused them. No direction or retreat action is prescribed.
def reward(ctx):
    penalty = -0.01 if ctx['next_multi_ally_hit'] >= 2 else 0.0
    shots = (ctx['next_ally_shot_observed'][0] * (ctx['ally_kind'][0] == 1)
             + ctx['next_ally_shot_observed'][1] * (ctx['ally_kind'][1] == 1)
             + ctx['next_ally_shot_observed'][2] * (ctx['ally_kind'][2] == 1)
             + ctx['next_ally_shot_observed'][3] * (ctx['ally_kind'][3] == 1)
             + ctx['next_ally_shot_observed'][4] * (ctx['ally_kind'][4] == 1))
    return penalty + 0.001 * shots + 0.002 * clip(ctx['visible_bane_hp_drop'] / 30.0, 0.0, 1.0)
