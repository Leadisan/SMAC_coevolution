"""Validate archived native outputs and count physically distinct retained replay paths."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def read(p):return json.loads(p.read_text())
def digest(p):return sha256(p.read_bytes()).hexdigest()
counts=Counter();unique=set();outcomes=Counter();unrecognized=[]
for f in sorted(HERE.rglob('result.json')):
    d=read(f)
    if 'archive' in d:
        receipt=f.parent.parent/'completion.json'
        if not receipt.exists() or read(receipt)['attempt']!=int(f.parent.name):continue
        assert digest(f)==read(receipt)['sha']
        assert d['episode']['complete'] and d['episode']['balance_audit']['passed']
        assert digest(f.parent/'trace.jsonl.gz')==d['trace_sha']
        replay=f.parent/'episode.SC2Replay';ref=d['episode']['replay_sha256'];out=d['episode']['outcome']
    elif isinstance(d.get('replay'),str) and len(d['replay'])==64 and (f.parent/'episode.SC2Replay').is_file():
        replay=f.parent/'episode.SC2Replay';ref=d['replay'];out=d['outcome']
    elif 'replay_sha' in d and 'replay' in d and isinstance(d['replay'],str):
        replay=(HERE/'group'/d['replay']).resolve()
        if not replay.exists():replay=next(p for p in f.parent.rglob('*.SC2Replay') if digest(p)==d['replay_sha'])
        ref=d['replay_sha'];out=d['outcome']
    else:
        unrecognized.append(str(f.relative_to(HERE)));continue
    assert out in ('win','loss','draw','timeout') and digest(replay)==ref,(f,out)
    unique.add(str(replay.resolve()));counts[f.relative_to(HERE).parts[0]]+=1;outcomes[out]+=1
model={}
for r in sorted((HERE/'model').glob('r*/client.json')):
    v=read(r); assert not v['is_error'] and (r.parent/'live.receipt').is_file()
    assert read(r.parent/'offline.check')['observed_requests']==1
    assert len((r.parent/'live.receipt').read_text().splitlines())==1
    model[r.parent.name]=[v['usage']['input_tokens'],v['usage']['output_tokens']]
out=dict(verified_result_records=counts,distinct_replay_paths=len(unique),outcomes_of_verified_records=outcomes,
         skipped_unrecognized=unrecognized,glm_tokens_input_output=model,
         counting='On-disk native result files with a matching replay hash (no symlink traversal to earlier projects). Some paired controls reuse earlier runs. This inventory does not count statistical comparisons or unique seeds.')
(HERE/'核验.json').write_text(json.dumps(out,indent=2)+'\n')
print(dict(counts),len(unique),'unrecognized',len(unrecognized),model)
