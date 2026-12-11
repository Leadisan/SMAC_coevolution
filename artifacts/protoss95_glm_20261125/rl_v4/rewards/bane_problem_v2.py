# Candidate problem reward, not a prescribed movement policy or proven skill.
# Run with unit_relational_v1 and reward_cap=0.25 (one L1 budget per episode).
# Simultaneous loss and cooldown reset remain public proxies, not causal labels.
def reward(ctx):
    penalty = -0.08 if ctx['next_multi_ally_hit'] >= 2 else 0.0
    shots = (ctx['next_ally_shot_observed'][0] * (ctx['ally_kind'][0] == 1)
             + ctx['next_ally_shot_observed'][1] * (ctx['ally_kind'][1] == 1)
             + ctx['next_ally_shot_observed'][2] * (ctx['ally_kind'][2] == 1)
             + ctx['next_ally_shot_observed'][3] * (ctx['ally_kind'][3] == 1)
             + ctx['next_ally_shot_observed'][4] * (ctx['ally_kind'][4] == 1))
    return penalty + 0.015 * shots + 0.04 * clip(ctx['visible_bane_hp_drop'] / 30.0, 0.0, 1.0)
