from replay import one,ProcessPoolExecutor,HERE
from pathlib import Path
import json
if __name__=='__main__':
    # All win-status flips in the first 30 common openings, plus two unchanged controls.
    rows=json.loads((HERE/'analysis/D_joint_focus.json').read_text())
    ids=[x['seed']-272800000 for x in rows[:30] if (x['base']=='win')!=(x['candidate']=='win')]
    ids+= [0,2]
    spec={'selection':'all win-status flips among first 30 matched openings, plus openings 0 and 2','ids':ids}
    (HERE/'pulse_frozen.json').write_text(json.dumps(spec))
    arms=['pulse_first','pulse_delete','pulse_actor','pulse_hydra','pulse_ling','pulse_bane']
    with ProcessPoolExecutor(3) as p:list(p.map(one,[('D',a,i) for i in ids for a in arms]))
