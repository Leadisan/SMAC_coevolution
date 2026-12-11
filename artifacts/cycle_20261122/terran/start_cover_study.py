from run import HERE,arm_lock
from queue_native import conn
from allocate import allocate
import json
if __name__=='__main__':
 arm='start_cover';arm_lock(arm);q=conn(); specific={'R3':[8,28],'R4':[12,16],'R5':list(range(17,41))}
 (HERE/'start_cover_protocol.json').write_text(json.dumps(dict(native_audit_indices=specific,primary_development='R5 new IDs 17–128 untouched at discovery; compare at first actual joint-action difference to retaining B. Cases where the original and candidate match throughout are counted as unchanged. Direct native start controller scheduled for 24 consecutive R5 cases and 4 mechanism checks regardless of their outcomes.',threshold=8,whole_skill_commit=True),indent=2))
 for st,idxs in specific.items():q.executemany("insert or ignore into jobs values(?,?,?,?,'pending')",[(st,arm,i,150) for i in idxs]);
 q.close();allocate();q=conn();q.execute("update jobs set tier=40 where status='pending' and arm='start_cover' and stage in ('R3','R4')");q.close()
