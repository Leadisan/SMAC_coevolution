"""Tool-free model inference, with immutable requests and locally enforced schema.

Codex uses its existing login. Credentials are never read, copied, or logged.
Provider failures never fall back to hand-authored plans.
"""
import argparse, json, subprocess, time, sys
from pathlib import Path
from common import ROOT,PROJECT,digest,save,runtime_env

def contract_schema(nskills=3):
 def obj(p): return {'type':'object','properties':p,'required':list(p),'additionalProperties':False}
 return obj({'hypothesis':{'type':'string'},'skills':{'type':'array','minItems':nskills,'maxItems':nskills,'items':obj({
 'skill_id':{'type':'integer','minimum':0,'maximum':nskills-1},'name':{'type':'string'},
 'description':{'type':'string'},'training_weight':{'type':'number','minimum':0.1,'maximum':0.8},
 'entropy_coef':{'type':'number','minimum':0.001,'maximum':0.1},
 'damage_weight':{'type':'number','minimum':0.,'maximum':1.},
 'survival_weight':{'type':'number','minimum':0.,'maximum':0.2}})},
 'routing':obj({'default_skill':{'type':'integer','minimum':0,'maximum':nskills-1},
 'low_health_skill':{'type':'integer','minimum':0,'maximum':nskills-1},
 'low_health_threshold':{'type':'number','minimum':0.1,'maximum':0.8},
 'enemy_visible_skill':{'type':'integer','minimum':0,'maximum':nskills-1},
 'option_horizon':{'type':'integer','minimum':2,'maximum':16}}),
 'expected_change':{'type':'string'}})

def validate_contract(value):
 import jsonschema
 jsonschema.validate(value,contract_schema())
 if sorted(s['skill_id'] for s in value['skills'])!=[0,1,2]: raise ValueError('skill ids must be distinct')
 if abs(sum(s['training_weight'] for s in value['skills'])-1)>1e-5: raise ValueError('training weights must sum to 1')
 return value

def request(payload,output,model='gpt-6-astra',timeout=240):
 out=Path(output); out.mkdir(parents=True,exist_ok=False)
 schema=contract_schema(); save(out/'schema.json',schema); save(out/'input.json',payload)
 instructions='''You are the high-level component in a controlled multi-agent RL experiment.
Use ONLY the supplied public environment specification and measured development evidence.
No tools, no files, no external search. Output JSON matching the schema.
There are 3 neural skill-conditioned policies, initially random, trained by recurrent PPO.
Your skill descriptions are HYPOTHESES, not already implemented capabilities.
Choose exploratory reward weights and sampling weights (sum exactly 1), and a routing plan.
Native positive damage progress is a training reward available to every baseline. Survival
reward uses only allied public health change. No hidden enemy state enters the actor or planner.
Routing assigns ONE shared skill ID to the whole team at each fixed-horizon option boundary.
It sees mean allied own-health ratio (dead allies count as zero) and team-union visible-enemy count.
Low mean health has priority, then enemy visible, then default. No per-unit routing is supported.
Keep skill IDs 0,1,2 stable. Change plans ONLY when evidence warrants it. Negative results matter.
Return concise reasoning in hypothesis/expected_change. Do not claim an experiment ran.
'''
 prompt=instructions+'\nINPUT_JSON:\n'+json.dumps(payload,sort_keys=True)
 (out/'prompt.txt').write_text(prompt)
 base=['codex','exec','--ignore-user-config','--ignore-rules','--ephemeral','--skip-git-repo-check','--sandbox','read-only','--model',model]
 for feature in ['apps','shell_tool','hooks','browser_use','computer_use','multi_agent']: base+=['--disable',feature]
 for key,val in {'web_search':'disabled','project_doc_max_bytes':0,'model_reasoning_effort':'medium','history.persistence':'none','log_dir':str(ROOT/'.cache/codex-log'),'sqlite_home':str(ROOT/'.cache/codex-state')}.items(): base+=['-c',key+'='+json.dumps(val)]
 base+=['--output-schema',str(out/'schema.json'),'--output-last-message',str(out/'response.raw.json'),'--json','--color','never','-']
 meta={'model_requested':model,'provider':'codex_existing_login','input_hash':digest(payload),'schema_hash':digest(schema),'tools_allowed':False,'status':'started','calls':1}
 save(out/'request.json',meta); start=time.monotonic()
 try:
  p=subprocess.run(base,input=prompt,text=True,capture_output=True,cwd=out,env=runtime_env(),timeout=timeout)
  events=[]; usage={}; actual_models=[]
  for line in p.stdout.splitlines():
   try: e=json.loads(line)
   except ValueError: continue
   events.append(e.get('type'))
   if e.get('model'): actual_models.append(e['model'])
   item=e.get('item',{})
   if item.get('type') in ['command_execution','file_change','mcp_tool_call','web_search','tool_call']: raise RuntimeError('unexpected tool execution')
   if e.get('type')=='turn.completed': usage=e.get('usage',{})
  if p.returncode or 'turn.completed' not in events:
   # Do not echo provider stderr, which may contain account metadata.
   meta['exit_code']=p.returncode; meta['event_types']=events
   raise RuntimeError('provider_call_failed')
  value=validate_contract(json.loads((out/'response.raw.json').read_text()))
  save(out/'response.json',value); meta.update(status='complete',usage=usage,model_reported=actual_models,response_hash=digest(value))
  return value
 except Exception as exc:
  meta.update(status='failed',error=type(exc).__name__+': '+str(exc)[:150]); raise
 finally:
  meta['seconds']=time.monotonic()-start; save(out/'result.json',meta)

if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('--input',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--model',default='gpt-6-astra'); a=p.parse_args()
 value=request(json.loads(a.input.read_text()),a.output,a.model); print(json.dumps({'status':'complete','output':str(a.output),'response_hash':digest(value)}))
