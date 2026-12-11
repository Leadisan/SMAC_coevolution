"""Predeclare a natural development panel and two genuine whole-game ground controls."""
import json
from run import HERE, arm_lock, load_config, generate_manifest, validate_manifest, sha, write
from queue_native import conn
from allocate import allocate

def main():
    cfg=load_config(5,'terran');cfg['unit_balance']='native';f=HERE/'panels'/'R5.json'; assert not f.exists()
    spec=generate_manifest(cfg,128,272222000);validate_manifest(spec);write(f,spec)
    (HERE/'R5_natural_protocol.json').write_text(json.dumps(dict(seed=272222000,n=128,sha256=sha(f),purpose='Standard natural development checkpoint for no-Medivac compact and dispersed rosters including ordinary mixed units. Prior panels R1-R4 provide training and hypothesis generation. On each no-medical roster pair the whole game against original champion (identical to B on no-medical by source); medical base requested for risk model provenance only.'),indent=2))
    for arm in ['volley_return','champ']:arm_lock(arm)
    q=conn(); jobs=[]
    for st in ['R1','R2','R3','R4','R5']:
        panel=json.loads((HERE/'panels'/f'{st}.json').read_text())['episodes']
        for i,e in enumerate(panel,1):
            if st=='R2' and i>64:continue
            roster=e['episode_config']['team_gen']['ally_team'];
            if st=='R5':jobs.append((st,'champ',i,100))
            if 'medivac' not in roster and (st=='R5' or roster.count('marauder')<3):jobs.append((st,'volley_return',i,100))
    q.executemany("insert or ignore into jobs values(?,?,?,?,'pending')",jobs);q.close();allocate()
if __name__=='__main__':main()
