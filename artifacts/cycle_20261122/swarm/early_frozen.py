"""Preserve the low-outlook four-decision game plan before a new native validation panel."""
from replay import HERE,native
import json,hashlib
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
cfg=native.load_config(5,'zerg');cfg['unit_balance']='native'
path=native.manifest('Y');m=native.generate_manifest(cfg,96,272803000);native.validate_manifest(m)
if path.exists():assert native.read(path)==m
else:native.put(path,m)
s=dict(selections=['chance_early','forecast'],starts=[272803000],n=96,
       development_prior='First 31 paired X games: 3 rescued, 0 lost. This new Y development panel tests transfer to a fresh seed range.',
       sha={name:sha(HERE/name) for name in ['risky_game.py','baseline_outlook.py','outlook_frozen.json','Y.json']})
dest=HERE/'chance_early_freeze_Y.json'
if dest.exists():assert json.loads(dest.read_bytes())==s
else:dest.write_text(json.dumps(s,indent=2)+'\n')
