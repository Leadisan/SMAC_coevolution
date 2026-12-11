from pathlib import Path
import hashlib,json
base=Path(__file__).resolve().parent;p=base/'deploy';res=json.loads((p/'client.json').read_text());cards=json.loads((p/'cards.json').read_text());assert not res['is_error'] and set(res['modelUsage'])=={'glm-5.3'}
x=json.loads(res['result'].strip().removeprefix('```json').removesuffix('```').strip())
assert all(x[k] in ('rule','old','injured') for k in ['control','parent','revised'])
want={'rule_wins':cards['rule_wins'],'revised_injured_moved':cards['arms']['revised_injured']['total'].get('moved',0),'revised_injured_return':cards['arms']['revised_injured']['total'].get('return',0)}
ok=x['witness']==want
r={'status':'frozen','factual_witness_matches':ok,'expected_witness':want,'model_response':x,'fallback':'rule if witness incorrect','cards_sha256':hashlib.sha256((p/'cards.json').read_bytes()).hexdigest(),**{k:x[k] if ok else 'rule' for k in ('parent','control','revised')}}
with (p/'frozen.json').open('x') as f:json.dump(r,f,ensure_ascii=False,indent=2)
print(r)
