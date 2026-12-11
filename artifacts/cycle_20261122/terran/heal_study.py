from run import HERE,arm_lock
from queue_native import conn
from allocate import allocate
import json
if __name__=='__main__':
    arm_lock('contest_heal');q=conn();ids={}
    for st in ['R3','R4','R5']:
        ids[st]=[i for i,e in enumerate(json.loads((HERE/'panels'/f'{st}.json').read_text())['episodes'],1) if 'medivac' in e['episode_config']['team_gen']['ally_team']]
        ref=['join_line','contest_heal'] if st=='R5' else ['contest_heal']
        q.executemany("insert or ignore into jobs values(?,?,?,?,'pending')",[(st,a,i,200) for a in ref for i in ids[st]])
    (HERE/'visible_recovery_protocol.json').write_text(json.dumps(dict(stage_ids=ids,branch='Guns already shooting at different targets; at least one target publicly recovered HP and remains near a visible Medivac. Reassign at most one ready legal shot if predicted time to a kill improves. R3/R4 guided development, R5 outcomes unopened at branch registration; other R5 experiment focuses on non-medical.'),indent=2));q.close();allocate()
