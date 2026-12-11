# Generated from model.json; positive gain selects the candidate.
def score(x):
    if x['mean_ally_hp'] <= 0.7954583333333334:
        if x['min_ally_hp'] <= 0.28125:
            return 0
        else:
            return 0.5
    else:
        if x['team_spread'] <= 0.04366277880649086:
            return 0
        else:
            return -0.5333333333333333
