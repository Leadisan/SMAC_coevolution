import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
phase = root / 'improve'
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def parse_result(folder):
    client = json.loads((folder / 'client.json').read_text())
    assert not client['is_error'] and client['num_turns'] == 1
    body = client['result'].strip()
    if body.startswith('```'):
        body = body[body.index('\n')+1:body.rindex('```')]
    return json.loads(body)

if __name__ == '__main__':
    decision = parse_result(phase)
    assert decision['witness'] == {'parent_moved': 56, 'parent_eligible': 37, 'prior_guided_moved': 6}
    assert decision['return_ce_weight'] in [.025,.05,.1,.2]
    record = dict(**decision, model='glm-5.3', status='frozen', human_requested='Freeze first-stage walker and train return phase only',
                  base_sha256='7a3639126ee039ad1519b975e1cc155b3f084509189b84fa561e984af1f49a18',
                  input_sha256=digest(phase / 'prompt.txt'), response_sha256=digest(phase / 'client.json'),
                  interpretation='At the same pre-handoff state the movement and probability of moving are fixed by construction. Any aggregate difference there can arise from prior trajectory divergence. Only post-move decisions are trainable.')
    (root / 'contract.json').write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n')
