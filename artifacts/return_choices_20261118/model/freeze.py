"""Check GLM's citation against a real paired game, freeze a single prospective hypothesis."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_text())

def parse_model(client):
    assert not client['is_error'] and client['num_turns'] == 1
    msg = client['result'].strip()
    if msg.startswith('```'):
        msg = msg[msg.index('\n')+1:msg.rindex('```')]
    return json.loads(msg)

def freeze():
    phase = HERE/'improve'
    bundle = read(phase/'shown.json')
    ref_cases = {case['id']: case for case in bundle['cases']}
    allowed = {(c['action'],c['predicate']):c['support'] for c in bundle['qualified']}
    client = read(phase/'client.json')
    model = parse_model(client)
    errors = []
    if model.get('decision') == 'test':
        selection = (model.get('action'),model.get('predicate'))
        if selection not in allowed:
            errors.append('action/predicate pair lacks prespecified discovery support')
    elif model.get('decision') == 'retain':
        selection = (None,None)
        if model.get('action') is not None or model.get('predicate') is not None:
            errors.append('retain conflicts with proposed executable fields')
    else:
        selection = (None,None)
        errors.append('unknown decision')
    cited = model.get('witness') or {}
    case = ref_cases.get(cited.get('id'))
    if case is None or any(cited.get(k)!=case[k] for k in ['immediate_outcome','alternative_outcome']):
        errors.append('cited game or paired outcomes do not match native evidence')
    if errors: selection=(None,None)
    record = {'status':'frozen','decision':'test' if selection!=(None,None) else 'retain',
              'action':selection[0],'predicate':selection[1],'support':allowed.get(selection),
              'factual_witness_verified':case is not None and all(cited.get(k)==case[k] for k in ('immediate_outcome','alternative_outcome')),
              'validation_errors':errors,'model_response':model,'discovery_cards_sha256':sha(HERE.parent/'analysis/discovery_cards.json'),
              'prompt_sha256':sha(phase/'prompt.txt'),'shown_sha256':sha(phase/'shown.json'),'client_sha256':sha(phase/'client.json'),
              'usage':{k:client['usage'].get(k,0) for k in ('input_tokens','output_tokens','cache_read_input_tokens','cache_creation_input_tokens')}}
    target=HERE/'frozen.json'
    assert not target.exists()
    temp=HERE/'freeze.pending'
    temp.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    temp.rename(target)
    print(json.dumps(record,ensure_ascii=False))

if __name__=='__main__':
    freeze()
