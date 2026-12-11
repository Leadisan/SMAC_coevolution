from run import HERE,arm_lock
from queue_native import conn
from allocate import allocate
import json
if __name__=='__main__':
 arm='first_contact';arm_lock(arm);q=conn();ref={}
 for st in ['R1','R3','R4','R5']:
  ref[st]=[i for i,e in enumerate(json.loads((HERE/'panels'/f'{st}.json').read_text())['episodes'],1) if 'medivac' not in e['episode_config']['team_gen']['ally_team']]
  q.executemany("insert or ignore into jobs values(?,?,?,?,'pending')",[(st,arm,i,150) for i in ref[st]])
 (HERE/'first_contact_protocol.json').write_text(json.dumps(dict(panels=ref,motivation='Current champion first contested decision can leave its directly threatened Marine firing while >2 marked foes enter. Retain named supporting guns and stop after at most 3 directed game steps. R5 unknown outcomes at registration, R1/R3/R4 used to design the rule.'),indent=2));q.close();allocate()
