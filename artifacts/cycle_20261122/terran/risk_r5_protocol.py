"""Test the already-frozen learned fitness trigger directly against B on R5's unexamined post-32 cases."""
from run import HERE,arm_lock
from queue_native import conn
from allocate import allocate
import json,datetime
if __name__=='__main__':
 p=HERE/'R5_risk_protocol.json';assert not p.exists();epi=json.loads((HERE/'panels'/'R5.json').read_text())['episodes'];ids=[i for i,e in enumerate(epi,1) if i>32 and 'medivac' in e['episode_config']['team_gen']['ally_team']]; z={'evidence':'v1 models trained on R1/R2. R3+R4 check threshold versus unconditional crossfire. Validate already-frozen upper on R5 33..128 against B, which uses the exact same fallback in new ground-only rosters.','at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'medical_ids':ids,'fallback':'On no-Medivac, both enrol_risk and join_line call the original champion.'};p.write_text(json.dumps(z,indent=2));arm_lock('enroll_risk1');q=conn();q.executemany("insert or ignore into jobs values('R5','enroll_risk1',?,100,'pending')",[(i,) for i in ids]);q.close();allocate()
