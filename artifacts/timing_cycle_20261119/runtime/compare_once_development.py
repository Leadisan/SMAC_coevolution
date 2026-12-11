"""Compare all auto-deployed R004 scheduler K1 games to prespecified development branches."""
import gzip
import json
from first_full import STUDY, OUT, read, save, sha, trace

PATH=STUDY/'evaluation/rounds/004/games/development/K1_Pr'
KEYS=('timing_state_before','timing_state_after','actions','masks','option_end','started','timing_deferred','timing_recheck')
cases=[x for x in read(OUT/'scheduler/scene_detail.json') if x['plan']==3]
assert len(cases)==64
matched=[]
for ref in cases:
    loc=PATH/f"{ref['scene']:03d}"
    completed=read(loc/'completed.json')
    where=loc/f"attempt-{completed['attempt']}"
    assert sha(where/'result.json')==completed['result_sha256']
    result=read(where/'result.json')
    assert sha(where/'trajectory.jsonl.gz')==result['trajectory_sha256']
    assert sha(where/'episode.SC2Replay')==result['archive']['replay_sha256']
    with gzip.open(where/'trajectory.jsonl.gz','rt') as f:actual=[json.loads(line) for line in f]
    old=trace(ref['one_shot']); epi=result['episode']
    assert epi['timing_once_first_step']==ref['anchor'] and epi['outcome']==ref['one'] and len(actual)==len(old)
    assert all(all(a[k]==b[k] for k in KEYS) for a,b in zip(actual,old))
    matched.append(dict(scene=ref['scene'],steps=len(actual),actual_sha256=result['trajectory_sha256'],reference_sha256=ref['one_shot']['trace_sha']))
save(STUDY/'runtime/once-parity/scheduler_actual_64.json',dict(scenes=len(matched),steps=sum(x['steps'] for x in matched),
     matched_fields=list(KEYS),cases=matched))
