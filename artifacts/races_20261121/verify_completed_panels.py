"""Audit each prospectively frozen paired panel as soon as all native receipts exist."""
import json
from pathlib import Path
import time
from audit_release import HERE,score
PANELS={
    'P1':('protoss/games/H/four_unit','specialist/games/H/blend'),
    'P2':('specialist/games/H2/four_unit','specialist/games/H2/formation_switch'),
    'P3':('protoss/games/H3/four_unit','protoss/games/H3/giant_cover_switch'),
    'T1':('terran/games/H1/base','terran/games/H1/gate'),
    'T2':('terran/games/H2/base','terran/games/H2/protect'),
    'T3':('terran/games/H3/base','terran/games/H3/champ'),
    'Z1':('zerg/games/test/base','zerg/games/test/tree1'),
    'Z2':('zerg/games/testB/tree1','zerg/games/testB/forecast'),
}
def count(folder):
    files='*/completion.json' if folder.parts[-4] in ('specialist','protoss') else '*/result.json'
    return len(list(folder.glob(files)))
if __name__=='__main__':
    folder=HERE/'audited';folder.mkdir(exist_ok=True)
    todo=dict(PANELS)
    while todo:
        for key,(bl,ca) in list(todo.items()):
            if (folder/(key+'.json')).exists():del todo[key];continue
            a,b=HERE/bl,HERE/ca
            if min(count(a),count(b))<300:continue
            stats=score(key,a,b)
            dst=folder/(key+'.json');tmp=dst.with_suffix('.tmp')
            tmp.write_text(json.dumps(stats,ensure_ascii=False,indent=2)+'\n');tmp.replace(dst)
            print(key,stats,flush=True);del todo[key]
        if todo:time.sleep(12)
