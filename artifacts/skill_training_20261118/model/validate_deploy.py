import json,hashlib,os
from pathlib import Path
p=Path(__file__).resolve().parent/'deploy'
def read(q):return json.loads(q.read_text())
def sha(q):return hashlib.sha256(q.read_bytes()).hexdigest()
res=read(p/'client.json')
assert not res['is_error'] and set(res['modelUsage'])=={'glm-5.3'}
s=res['result'].strip().removeprefix('```json').removesuffix('```').strip()
x=json.loads(s); row=read(p/'cards.json')
assert set(x)=={'control','guided','rule_wins','reason','risk'}
assert x['control'] in ('rule','old','injured') and x['guided'] in ('rule','old','injured')
assert type(x['rule_wins']) is int and x['rule_wins']==row['rule_wins']
assert isinstance(x['reason'],str) and isinstance(x['risk'],str)
record=dict(status='frozen',control=x['control'],guided=x['guided'],model_response=x,cards_sha256=sha(p/'cards.json'),prompt_sha256=sha(p/'prompt.txt'),client_sha256=sha(p/'client.json'),scope='development data only; actual GLM inference, no upper weights trained')
out=p/'frozen.json'
with out.open('x') as f:json.dump(record,f,ensure_ascii=False,indent=2)
print(x)
