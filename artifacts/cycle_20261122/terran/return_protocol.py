from pathlib import Path
import json
from run import HERE,arm_lock
from queue_native import conn
from allocate import allocate

def main():
    arm='deny_return';arm_lock(arm);q=conn();meta={}
    for st in ['R1','R2','R3','R4']:
        ids=[]
        for i,r in enumerate(json.loads((HERE/'panels'/(st+'.json')).read_text())['episodes'],1):
            u=r['episode_config']['team_gen']['ally_team'];
            if 'medivac' not in u and u.count('marauder')>=3 and (st!='R2' or i<=64):ids.append(i)
        meta[st]=ids
    (HERE/'return_threat_protocol.json').write_text(json.dumps(dict(arm=arm,sets=meta,motivation='R3 early compact four Marauders/one Marine lose own Marine at step 3 or 6 even after focusing the opposing Marine. Estimate enemy return threat divided by cycles to disable, preserve actual aim availability and one-shot finishes. R3/R4 evidence was examined in design; require another untouched panel for confirmation.'),indent=2))
    q.executemany("insert or ignore into jobs values(?,?,?,?,'pending')",[(st,arm,i,200) for st,ids in meta.items() for i in ids]);q.close();allocate()
if __name__=='__main__':main()
