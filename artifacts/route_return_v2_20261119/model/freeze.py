"""Freeze a real model choice and validate the movement versus stop witnesses."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_text())

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def answer_for(folder, budget):
    client = read(folder / 'client.json')
    assert not client['is_error'] and client['num_turns'] == 1
    receipt = read(folder / 'live.receipt')
    assert receipt['model'] == 'glm-5.3' and receipt['request_count'] == 1 and receipt['max_tokens'] <= budget
    raw = client['result'].strip()
    if raw.startswith('```'):
        raw = raw.split('\n', 1)[1].rsplit('```', 1)[0]
    return json.loads(raw), client['usage']

phases = [('improve', 1200), ('verify', 768), ('confirm', 320)]
answers, usages = zip(*(answer_for(HERE / name, limit) for name, limit in phases))
first, second, final = answers
w = second['witness']
assert w['scene'] == 3 and w['step'] == 26 and type(w['return_action_won']) is bool
for key, returns in [('return_action', True), ('no_return_action', False)]:
    action = w[key]
    assert action in (3,4)
    branch = read(HERE.parent / 'evidence' / 'games' / '10' / f'action-{action}' / 'result.json')
    assert bool(branch['stats']['bound_reset_steps']) == returns
    if returns:
        assert (branch['episode']['outcome'] == 'win') == w['return_action_won']
assert final['decision'] in ('train','retain') and final['focus'] in ('survival_first','joint_return')
assert final['joint_weight'] in (.05,.10,.20)
assert all(type(final[k]) is bool for k in ('d8_moving_attack_won','d8_stop_won','d8_any_reduced_won'))
replays = {a: read(HERE.parent / 'evidence' / 'games' / '09' / f'action-{a}' / 'result.json')['stats'] for a in (1,2,5)}
assert [a for a in (2,5) if replays[a]['bound_reset_steps']] == [final['d8_moving_attack_action']]
assert (replays[final['d8_moving_attack_action']]['outcome'] == 'win') == final['d8_moving_attack_won']
assert (replays[1]['outcome'] == 'win') == final['d8_stop_won']
assert any(v['safer'] and v['outcome'] == 'win' for v in replays.values()) == final['d8_any_reduced_won']
record = dict(status='frozen', decision=final['decision'], focus=final['focus'], joint_weight=final['joint_weight'],
    loss_multiplier={'survival_first':1.0, 'joint_return':0.5}[final['focus']], witness_verified=True,
    facts={'D3t26':w,'D8t17':final}, choices=[{k:a[k] for k in ('decision','focus','joint_weight')} for a in answers],
    prediction=second['prediction'], falsifier=second['falsifier'],
    correction='First response misreported the stop outcome. Second response identified the stop outcome and both D3 movements but mislabeled D8 stop as a move. Final reply validated against the action 1, 2 and 5 native branches; use the verified facts only.',
    usage={k:sum(u.get(k,0) for u in usages) for k in ('input_tokens','output_tokens','cache_read_input_tokens','cache_creation_input_tokens')},
    provenance={name:{file:digest(HERE/name/file) for file in ('prompt.txt','client.json','live.receipt')} for name,_ in phases},
    protocol_sha256=digest(HERE.parent / 'PROTOCOL.md'))
with (HERE / 'contract.json').open('x') as stream:
    json.dump(record,stream,ensure_ascii=False,indent=2); stream.write('\n')
print(json.dumps({k:record[k] for k in ('decision','focus','joint_weight','usage','facts','prediction')},ensure_ascii=False))
