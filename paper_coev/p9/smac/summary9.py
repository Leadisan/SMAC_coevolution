import numpy as np
def details(e):
    t = np.asarray(e["trace"])
    when = lambda x: int(np.flatnonzero(x)[0]) if x.any() else -1
    link = when((t[:, 0] == 5) & (t[:, 12] >= 0) & (t[:, 12] <= 6))
    joint = when((t[:, 0] == 5) & (t[:, 13] > 0) & (np.arange(len(t)) >= link)) if link >= 0 else -1
    death = when(t[:, 0] < 5)
    en_down = when(t[:, 19] > 0)
    lead_hp_link = round(float(t[link, 15] + t[link, 16]) / 200.0, 3) if link >= 0 else -1.0
    alive_at_kill = int(t[en_down, 0]) if en_down >= 0 else -1
    return dict(
        link=link,
        joint=joint,
        first_loss=death,
        enemy_down=en_down,
        lead_hp_link=lead_hp_link,
        alive_at_kill=alive_at_kill,
        win=e["win"],
        ticks=len(t),
    )


