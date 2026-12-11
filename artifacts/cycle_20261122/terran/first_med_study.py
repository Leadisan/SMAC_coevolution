from run import HERE,arm_lock
from queue_native import conn
from allocate import allocate
import json
if __name__=='__main__':
 arm='medical_contact';arm_lock(arm);q=conn();ref={}
 for st in ['R2','R3','R4','R5']:
  ref[st]=[i for i,e in enumerate(json.loads((HERE/'panels'/f'{st}.json').read_text())['episodes'],1) if 'medivac' in e['episode_config']['team_gen']['ally_team'] and (st!='R2' or i in [23,55,63,64])]
  arms=['join_line',arm] if st=='R2' else [arm];q.executemany("insert or ignore into jobs values(?,?,?,?,'pending')",[(st,a,i,150) for a in arms for i in ref[st]])
 (HERE/'first_medical_protocol.json').write_text(json.dumps(dict(panels=ref,motivation='Check whether two supporting rifles can cover a first-contact move when one or two active Medivacs give too little immediate healing to stop drain. Use same three-step bound and keep the medical controls intact. R2 known samples are diagnostics only.'),indent=2));q.close();allocate()
