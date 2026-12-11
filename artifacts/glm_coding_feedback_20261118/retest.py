from pathlib import Path
import asyncio,json,sys
out=Path(__file__).resolve().parent;root=out.parents[1];sys.path[:0]=[str(root),str(root/'smacv2')]
from hierarchical_coevolution.study import FLAGS,PlanManager,read,write,runner,skill_runtime,validate_manifest,validate_plan,sha,check_sources
p=root/'artifacts/coevolution_start_v2_20261116';check_sources(p)
f=read(out/'protocol.json'); assert sha(p/'plans/initial.json')==f['plan_hash'] and sha(p/'development.json')==f['manifest_hash']
client=json.JSONDecoder().raw_decode((out/'client_result.txt').read_text())[0]
assert client['is_error']==False and set(client['modelUsage'])=={'glm-5.3'}
edit=json.loads(client['result']);plan=read(p/'plans/initial.json');c=plan['rules'][edit['rule']]['all'][edit['condition']];assert c['threshold']!=edit['threshold'];c['threshold']=edit['threshold'];plan['rationale']=edit['reason'];validate_plan(plan)
planpath=out/'candidate.json'
if planpath.exists():assert read(planpath)==plan
else:write(planpath,plan)
base=skill_runtime.load_manager('current')
skill_runtime.load_manager=lambda version='current':lambda **kw: PlanManager(base,arm='C',plan=plan,plan_sha256=sha(planpath),**kw)
m=read(p/'development.json');validate_manifest(m)
o=out/'retest'
args=runner.parser().parse_args(['run',*FLAGS,'--manifest',str(p/'development.json'),'--output-dir',str(o),'--sc2-path',str(root/'StarCraftII')])
r=asyncio.run(runner.evaluate(args,m,'adaptive-skill',o)); assert r['status']=='complete',r.get('error')
