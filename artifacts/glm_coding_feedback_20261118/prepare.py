from pathlib import Path
import json,collections,sys,hashlib
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root))
from hierarchical_coevolution.study import require_audit,read,sha,execution_sources
p=root/'artifacts/coevolution_start_v2_20261116'
require_audit(p,'development_audit.json',{'A':'development/A','B':'development/B'})
old=read(p/'protocol.json')['execution_source_hashes']
diff=[k for k,v in old.items() if sha(root/k)!=v]
print('changed source files:',diff)
assert not [k for k in diff if k!='hierarchical_coevolution/llm_bridge.py']
es=read(p/'development/B/episodes.json');ctrl=read(p/'development/A/episodes.json')
assert all(a['initial_state_sha256']==b['initial_state_sha256'] and a['scenario_sha256']==b['scenario_sha256'] for a,b in zip(es,ctrl))
cs=collections.defaultdict(collections.Counter)
for s in (p/'development/B/events.jsonl').open():
 e=json.loads(s);c=e.get('coevolution')
 if e['event']=='skill_step' and c and c['decision_boundary']:cs[e['episode']][c['choice']]+=1
lines=[]
for a,b in zip(ctrl,es):
 i=b['episode'];counts=cs[i];lines.append(f"{i}: {a['outcome'][0]}/{b['outcome'][0]} "+'/'.join(str(counts[k]) for k in ['adaptive_defensive','cover_retreat','focus_fire','adaptive_balanced']))
prompt="""Review a StarCraft II game policy configuration. Propose ONE threshold edit to plan B based on eight real development games. First matching rule wins; default adaptive_balanced. Rules: 0 low_ally_fraction>=0.4 -> adaptive_defensive; 1 min_ally_hp<=0.2 AND available_attack_fraction>=0.4 -> cover_retreat; 2 available_attack_fraction>=0.6 AND ready_fraction>=0.6 -> focus_fire. Table: game, outcomes always-balanced/B, counts of B decisions defensive/cover/focus/balanced.\n"""+'\n'.join(lines)+"""\nReply only JSON {"rule":0,"condition":0,"threshold":0.5,"reason":"short hypothesis"} using zero-based indices, threshold in [0,1], different from existing value. No tools."""
(out/'prompt.txt').write_text(prompt)
(out/'protocol.json').write_text(json.dumps(dict(baseline=str(p/'development/B'),plan_hash=sha(p/'plans/initial.json'),manifest_hash=sha(p/'development.json'),prompt_hash=sha(out/'prompt.txt'),source_changes=diff,scenario_count=8,split='development, feedback-exposed',metric='paired win/loss changes and actual selection changes; no promotion',requests=1),indent=2))
print(prompt)
