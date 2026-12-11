"""Generate the parameterised copies used by arms fm_* (forward-model threshold) and w_* (all scoring weights).

Every copy keeps the frozen behaviour when nothing is set. Frozen files are never modified.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rep(text, old, new, name):
    assert text.count(old) == 1, (name, text.count(old), old[:70])
    return text.replace(old, new)


def write(rel, text):
    (HERE / rel).write_text(text)
    print('wrote', rel)


# --- contact controller with settable target-scoring weights -----------------------------
s = (HERE / 'team_tactics/policy.py').read_text()
s = rep(s, '"""Team-level micro for the three Protoss units in this SMACv2 game."""',
        '"""Team-level micro for the three Protoss units, with target-scoring weights read from opening_config.\n\nCopy of team_tactics_20261119/policy.py. With no weights set every expression has the frozen value."""', 'doc')
s = rep(s, "    target = min(enemies, key=lambda e: turns_to_contact(e) - (1.6 if e == focus else 0))\n",
        "    target = min(enemies, key=lambda e: turns_to_contact(e) - (WEIGHTS()['approach_focus'] if e == focus else 0))\n", 'approach')
s = rep(s, '''class TeamPolicy:
    def __init__(self, variant):
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        self.last_focus = None
''', '''DEFAULT_WEIGHTS = dict(gap=.8, illegal=.65, unready=.77, val_colossus=1.8, val_stalker=1.12, prior=1.12,
                        splash=.65, zealot_distance=.35, overkill=1., approach_focus=1.6)


def WEIGHTS():
    import opening_config
    chosen = opening_config.CONFIG.get('p') or {}
    weights = dict(DEFAULT_WEIGHTS)
    for key in DEFAULT_WEIGHTS:
        if key in chosen:
            weights[key] = float(chosen[key])
    return weights


class TeamPolicy:
    def __init__(self, variant):
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        self.w = WEIGHTS()
        self.last_focus = None
''', 'class')
s = rep(s, '        actors = list(payload["questions"])\n', '        actors = list(payload["questions"])\n        w = self.w\n', 'actors')
s = rep(s, '''                access = 1.0 / (1.0 + .8*gap)
                if e not in legal[a]:
                    access *= .65
                ready = allies[a]["weapon_cooldown_loops"] <= state["step_mul"]
                future_volley += hit[a,e] * access * (1.0 if ready else .77)
            value = {"colossus": 1.8, "stalker": 1.12}.get(species(enemy), 1.0)
            prior = 1.12 if enemy["tag"] == self.last_focus else 1.0
''', '''                access = 1.0 / (1.0 + w['gap']*gap)
                if e not in legal[a]:
                    access *= w['illegal']
                ready = allies[a]["weapon_cooldown_loops"] <= state["step_mul"]
                future_volley += hit[a,e] * access * (1.0 if ready else w['unready'])
            value = {"colossus": w['val_colossus'], "stalker": w['val_stalker']}.get(species(enemy), 1.0)
            prior = w['prior'] if enemy["tag"] == self.last_focus else 1.0
''', 'score')
s = rep(s, '            preferred = [e for e in choices if allocated[e] < enemies[e]["effective_health"]]\n',
        '            preferred = [e for e in choices if allocated[e] < w[\'overkill\']*enemies[e]["effective_health"]]\n', 'preferred')
s = rep(s, '                    rank *= 1 + .65*splash_neighbors(unit["position"], enemies[e], enemies)\n',
        '                    rank *= 1 + w[\'splash\']*splash_neighbors(unit["position"], enemies[e], enemies)\n', 'splash')
s = rep(s, '                    rank /= 1 + .35*state["relations"][a][e]["distance"]\n',
        '                    rank /= 1 + w[\'zealot_distance\']*state["relations"][a][e]["distance"]\n', 'zealot')
write('team_tactics/policy_param.py', s)

t = (HERE / 'team_tactics/staged_v2.py').read_text()
write('team_tactics/staged_v4.py', rep(t, "Combat=local('policy').TeamPolicy", "Combat=local('policy_param').TeamPolicy", 'staged'))
u = (HERE / 'team_tactics/split_muster_v2.py').read_text()
u = rep(u, "load('policy.py', branch)", "load('policy_param.py', branch)", 'split policy')
u = rep(u, "load('staged_v2.py', 'muster2' if mode == 'muster2' else branch)", "load('staged_v4.py', 'muster2' if mode == 'muster2' else branch)", 'split staged')
write('team_tactics/split_muster_v4.py', u)

# --- forward-model entry with settable weights ---------------------------------------------
f = (HERE / 'skills/fm/policy_fm.py').read_text()
f = rep(f, '''        fmt = opening_config.CONFIG.get('fmt')
        if fmt:
            c_double.in_dll(self.lib, 'glm_threshold').value = float(fmt)
''', '''        knobs = opening_config.CONFIG.get('p') or {}
        for symbol, key in (('glm_threshold', 'fmt'), ('glm_w_hp', 'f_hp'), ('glm_w_shots', 'f_shots'), ('glm_w_change', 'f_change')):
            if key in knobs:
                c_double.in_dll(self.lib, symbol).value = float(knobs[key])
''', 'fm')
write('skills/fm/policy_fm2.py', f)

# --- wrapper that forwards weight settings to the controllers ------------------------------
m = (HERE / 'skills/muster5.py').read_text()
m = rep(m, 'Usage as an arm: variant = "<muster params>|fm=<on|off>|leash=<on|off>", e.g. "anchor=median|leash=on".',
        'Usage as an arm: p_<weight>=<value> pairs are forwarded to the contact controller; fmt=<threshold> and\np_f_hp / p_f_shots / p_f_change go to the forward model.', 'muster doc')
m = rep(m, "COPY = ROOT / 'artifacts/protoss95_glm_20261125/team_tactics/split_muster_v2.py'",
        "COPY = ROOT / 'artifacts/protoss95_glm_20261125/team_tactics/split_muster_v4.py'", 'muster copy')
m = rep(m, "incumbent = by_path('glm_incumbent_forward_model_muster2', HERE / 'fm/policy_fm.py')",
        "incumbent = by_path('glm_incumbent_forward_model_muster2', HERE / 'fm/policy_fm2.py')", 'muster incumbent')
m = rep(m, "    muster = {k: v for k, v in params.items() if k not in ('fm', 'leash')}\n",
        "    muster = {k: v for k, v in params.items() if k not in ('fm', 'leash') and not k.startswith('p_')}\n    knobs = {k[2:]: v for k, v in params.items() if k.startswith('p_')}\n    if params.get('fmt'):\n        knobs['fmt'] = params['fmt']\n", 'muster knobs')
m = rep(m, "    fmt = params.get('fmt')\n    return dict(muster=muster, fm=params.get('fm', 'on'), leash=params.get('leash', 'off') == 'on', fmt=float(fmt) if fmt else None)",
        "    return dict(muster=muster, fm=params.get('fm', 'on'), leash=params.get('leash', 'off') == 'on', fmt=None, knobs=knobs)", 'muster return')
m = rep(m, "        opening_config.CONFIG.update(dispersed='muster2', muster=self.cfg['muster'], fmt=self.cfg['fmt'])",
        "        opening_config.CONFIG.update(dispersed='muster2', muster=self.cfg['muster'], fmt=self.cfg['fmt'], p=self.cfg['knobs'])", 'muster config')
write('skills/muster6.py', m)

base = (HERE / 'skills/support.py').read_text()


def hold_wrapper(inner_module, doc):
    x = rep(base, "import muster3\n", "import %s as muster3\n" % inner_module, 'support import')
    x = rep(x, '"""Team-support rules on top of the frozen deployment.', '"""%s' % doc, 'support doc')
    x = rep(x, "    return cfg\n\n\nclass TeamPolicy:", "    cfg['_pass'] = '|'.join('%s=%s' % (k, v) for k, v in cfg.items() if k.startswith('p_') or k == 'fmt')\n    return cfg\n\n\nclass TeamPolicy:", 'support pass')
    x = rep(x, "        self.inner = muster3.TeamPolicy('')\n", "        self.inner = muster3.TeamPolicy(cfg['_pass'])\n", 'support inner')
    x = rep(x, "        self.cfg = parse(variant)\n        self.variant = variant\n", "        cfg = parse(variant)\n        self.cfg = cfg\n        self.variant = variant\n", 'support cfg')
    return x


write('skills/support8.py', hold_wrapper('muster5', 'Team-support rules on top of the frozen deployment (forward-model threshold settable).'))
write('skills/support9.py', hold_wrapper('muster6', 'Team-support rules on top of the frozen deployment (forward-model and contact-controller weights settable).'))
print('done')
