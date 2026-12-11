from pathlib import Path
import json,hashlib,datetime
base=Path(__file__).resolve().parent
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
m=base/'combined'; result=read(m/'client.json')
assert result['is_error']==False and set(result['modelUsage'])=={'glm-5.3'}
s=result['result'].strip().removeprefix('```json').removesuffix('```').strip()
proposal=json.loads(s)
def get_actions(arm):
 path=base.parents[2]/'artifacts/coevolution_start_v2_20261116/development'/arm/'events.jsonl'
 seq=(json.loads(l) for l in path.open());return next(e['actions'] for e in seq if e.get('episode')==6 and e.get('event')=='step' and e.get('game_loop')==162)
a,b=map(get_actions,'AB');diff=[i for i,(x,y) in enumerate(zip(a,b)) if x!=y];assert diff==[1]
actual=['win','loss','u1',a[1],b[1]]
w=proposal['witness']
checks={'outcomes':w[:2]==actual[:2],'unit':w[2]==actual[2],'submitted_vectors_match':w[3:]==[a,b],'witness_schema_and_facts':w==actual,'counterexample_D4':'D4-S40' in proposal['counterexample'],'plan_identifiers':all(proposal[k] in ('P0','Pgate') for k in ['K0_plan','K1_plan'])}
usage={}
for name in ('diagnosis_attempt1','diagnosis','combined'):
 r=read(base/name/'client.json');u=r['usage'];usage[name]={'input':u['input_tokens'],'out':u['output_tokens'],'error':r['is_error'],'message_calls':read(base/name/'live.receipt')['request_count']}
record={'frozen_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'model_visible_data':'development only, paired cards in single context','dev_cards_sha256':h(base.parent/'analysis/development_capabilities.json'),'prompt_sha256':h(m/'prompt.txt'),'raw_response_sha256':h(m/'client.json'),'expected_witness':actual,'reported_witness':w,'checks':checks,'observed_model_choices':[proposal['K0_plan'],proposal['K1_plan']],'eligibility':'rejected factual witness, no model-driven candidate or preference update; descriptive choices retained without credit; old P0 stays by default','usage':usage}
dest=m/'adjudication.json'
if not dest.exists():dest.write_text(json.dumps(record,ensure_ascii=False,indent=2))
print(checks,usage)
