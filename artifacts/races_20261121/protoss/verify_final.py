"""Recheck all H3 deployed dependencies, native receipts and manifest uniqueness on disk."""
from pathlib import Path
import subprocess,json,collections
from experiment import HERE,ROOT,native
from assess import game
s='H3';target='giant_cover_switch';m=native.read(native.manifest(s));selection=native.read(HERE/'selection_H3.json');assert selection==native.read(HERE.parent/'specialist'/'primary_H3.json');assert selection['manifest_sha']==native.sha(native.manifest(s));assert selection['arm_sha']==native.sha(native.arm_path(target))
seeds={e['sc2_seed'] for e in m['episodes']};hashes={e['sha256'] for e in m['episodes']};assert len(seeds)==len(hashes)==300
files=subprocess.check_output(['rg','--files','artifacts','-g','*.json'],cwd=ROOT,text=True).splitlines();seen={};others=[]
for f in files:
 p=ROOT/f
 if ('manifest' not in p.name.lower() and 'manifests' not in p.parts) or p.resolve()==native.manifest(s).resolve():continue
 try:q=json.loads(p.read_text())
 except (UnicodeDecodeError,json.JSONDecodeError):continue
 if not isinstance(q,dict) or not q.get('episodes') or not isinstance(q['episodes'][0],dict) or not {'sc2_seed','sha256'}<=set(q['episodes'][0]):continue
 episodes=q['episodes'];ss={e['sc2_seed'] for e in episodes};hh={e['sha256'] for e in episodes};duplicate=bool(seeds&ss or hashes&hh)
 if duplicate and ss==seeds and hh==hashes and native.sha(p)==selection['manifest_sha']:continue
 assert not duplicate,(f,len(seeds&ss),len(hashes&hh));seen[f]=len(episodes)
out={}
for arm in ('four_unit',target):
 h=native.sha(native.arm_path(arm));lock=native.read(native.arm_path(arm));native.verify(lock['sources']);scores=collections.Counter();steps=0;unique=set();attempts=collections.Counter()
 for i,x in enumerate(m['episodes'],1):
  e,rows=game(s,arm,i,True);home=native.home(s,arm,i);rc=native.read(home/'completion.json');d=home/str(rc['attempt']);rr=native.read(d/'result.json');assert native.read(d/'exit.json')['code']==0
  assert rr['arm_sha']==h and rr['manifest_sha']==selection['manifest_sha'] and e['sc2_seed']==x['sc2_seed'] and e['scenario_sha256']==x['sha256'] and e['steps']==len(rows);unique.add(e['initial_state_sha256']);scores[e['outcome']]+=1;steps+=len(rows);attempts[rc['attempt']]+=1
 assert len(unique)==300;out[arm]=dict(scores=dict(scores),decisions=steps,manifest_verified=True,frozen_source_count=len(lock['sources']),receipt_attempts=dict(attempts))
report={'arm':target,'n':300,'scores':out,'other_native_scenario_manifests_checked':len(seen),'stored_manifest_references':sum(seen.values()),'seed_or_scenario_hash_collisions':0,'checked_method':'All native configuration JSON files under artifacts with manifest in the filename or a manifests directory and both sc2_seed and sha256 per episode. Ignore byte-identical copies of the H3 manifest itself. Verified every arm/source hash, clean exits, receipt, trace, SC2Replay, initial-state uniqueness, scene hash, seed and decision count.'}
native.write(HERE/'reports'/'H3_release_audit.json',report);print(report)
