from pathlib import Path
import json,hashlib
base=Path(__file__).resolve().parent
p=base/'improve';res=json.loads((p/'client.json').read_text());assert not res['is_error'] and set(res['modelUsage'])=={'glm-5.3'}
x=json.loads(res['result'].strip().removeprefix('```json').removesuffix('```').strip());assert x['witness']=={'eligible_bound_windows':41,'first_stop':38}
assert x['decision'] in ('train','defer') and x['diagnosis'] in ('owner_action','handoff_only','unknown')
assert type(x['coefficient']) in (float,int) and x['coefficient'] in (0,.1,.25,.5,1.)
if x['decision']=='train':assert x['diagnosis']=='owner_action' and x['coefficient']>0
x.update(authorized=x['decision']=='train',weight_ready=.025,weight_safety=.01,skill_id='stalker_cooldown_return',model='glm-5.3',previous='guided v8 for each seed',source_sha256=hashlib.sha256((p/'client.json').read_bytes()).hexdigest(),prompt_sha256=hashlib.sha256((p/'prompt.txt').read_bytes()).hexdigest())
dest=base/'contract.json';assert not dest.exists();t=dest.with_suffix('.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2));t.rename(dest);print(x)
