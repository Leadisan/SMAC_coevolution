"""Finalize mechanism contrasts only after all corresponding un-imputed native games are present."""
from summary import P,rows
from phase_audit import audit
from start_cover_audit import audit as start_audit
import json
if __name__=='__main__':
 for st in ['R1','R3','R4','R5']:
  start_audit(st)
  for a,p,k in [('first_contact','first_contact_protocol.json','panels'),('contest_heal','visible_recovery_protocol.json','stage_ids')]:
   f=P/f'{st}_{a}_mechanism.json';ids=json.loads((P/p).read_text())[k].get(st)
   if not ids or f.exists():continue
   base='join_line' if a=='contest_heal' else ('support_shot' if st=='R4' else 'champ')
   if set(ids)<=set(rows(st,a))&set(rows(st,base)):audit(st,a)
