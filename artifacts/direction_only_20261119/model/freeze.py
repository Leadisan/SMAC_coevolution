"""Freeze the reviewer's selected direction-learning intervention and provenance."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_text())

def freeze(name):
    work=ROOT/name
    official=read(work/'live.receipt'); client=read(work/'client.json')
    assert official['request_count']==1 and official['model']=='glm-5.3' and official['max_tokens']<=512
    assert not client['is_error'] and client['num_turns']==1
    raw=client['result'].strip()
    if raw.startswith('```'):
        raw=raw.split('\n',1)[1].rsplit('```',1)[0]
    x=json.loads(raw)
    assert x['decision'] in ('train','retain')
    if x.get('method') == 'reference_pair':
        assert x['feature_set'] in ('contact_clearance','clearance_motion')
        assert x['regression_cost'] in (1,1.5,2) and x['switch_margin'] in (.02,.04,.06)
    else:
        assert x['label_mode'] in ('safe_return','joint_only')
        assert x['loss_weight'] in (0.5,1) and x['switch_margin'] in (0.02,0.05,0.10)
    assert x['evidence_ids']==read(work/'expected_ids.json') and x['prediction'].strip()
    usage={k:client['usage'].get(k,0) for k in ('input_tokens','output_tokens','cache_read_input_tokens','cache_creation_input_tokens')}
    record=dict(x,status='frozen',round=name,usage=usage,prompt_sha256=digest(work/'prompt.txt'),client_sha256=digest(work/'client.json'),protocol_sha256=digest(ROOT.parent/'PROTOCOL.md'))
    with (work/'contract.json').open('x') as out:
        json.dump(record,out,indent=2,ensure_ascii=False);out.write('\n')
    print(json.dumps(record,ensure_ascii=False))

if __name__=='__main__':freeze(sys.argv[1])
