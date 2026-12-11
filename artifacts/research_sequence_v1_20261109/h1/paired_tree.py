"""Exported H1 invocation tree. Values estimate paired terminal win differences.
Fixed-target attack commitment under the documented shared BASE/executor.
None means skip; integers mean control-step launch delays.
"""

def decide(features):
    if features['legal_target_hp_mean'] <= 0.46020833333333333:
        # training scene groups=7; estimated deltas [now,d2,d4]=[0.2857142857142857, 0, 0.14285714285714285]
        return 0
    else:
        if features['own_recent_loss_fraction'] <= 0.051458333333333335:
            # training scene groups=6; estimated deltas [now,d2,d4]=[-0.3333333333333333, 0, 0]
            return None
        else:
            # training scene groups=11; estimated deltas [now,d2,d4]=[0, 0, 0]
            return None
