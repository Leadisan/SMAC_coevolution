import json,re,hashlib
from pathlib import Path
base=Path(__file__).resolve().parent
p=base/'improve'
d=json.loads((p/'client.json').read_text())
assert not d['is_error'] and set(d['modelUsage'])=={'glm-5.3'}
s=d['result'].strip().removeprefix('```json').removesuffix('```').strip()
x=json.loads(s);assert set(x)==set('decision skill_id source weight_ready weight_safety case_id hypothesis falsifier limitation'.split())
assert x['decision'] in ('train_pilot','no_change')
assert x['skill_id']=='stalker_cooldown_return' and x['source']=='human_seed'
assert all(type(x[k]) in (int,float) and x[k] in (0,.01,.025,.05) for k in ('weight_ready','weight_safety'))
assert x['case_id'] and x['case_id'] in (p/'prompt.txt').read_text().split('本次 mode=IMPROVE')[0]
if x['decision']=='train_pilot':assert x['weight_ready']+x['weight_safety']>0
x.update(authorized=x['decision']=='train_pilot',model=d['modelUsage'].keys().__iter__().__next__(),training_role='weights selected by GLM, metric definitions and pilot task human-specified',source_sha256=hashlib.sha256((p/'client.json').read_bytes()).hexdigest(),prompt_sha256=hashlib.sha256((p/'prompt.txt').read_bytes()).hexdigest())
dest=base/'contract.json';temp=dest.with_suffix('.tmp');temp.write_text(json.dumps(x,ensure_ascii=False,indent=2));assert not dest.exists();temp.rename(dest);print(json.dumps(x,ensure_ascii=False))
