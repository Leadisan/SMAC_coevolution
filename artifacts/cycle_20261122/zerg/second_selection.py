from data import *
import datetime,time,subprocess,sys
CAND=['clean_end_17','finish_ready_17','finish_weak_17','finish_last_17'];target=30
rule=dict(written=datetime.datetime.now(datetime.timezone.utc).isoformat(),candidates=CAND,primary_development_split='qualify',indices=[0,target-1],selection='Rank the four pre-declared policies by matched net wins against frozen forecast on the first 30 complete, default separately seeded development openings (272110000+); tie order favors the native-branch-trained endgame policy, then the simpler one-shot finisher. Evaluate the selected genuine new lower behavior even if the estimated benefit is zero, explicitly report lack of evidence. No formal outcome or old mixed/quickload training label is used.',second_formal='confirm2, 3x100 fresh paired scenarios 271110000,271111000,271112000; same declared native CreateGame harness as control. Exact McNemar and Wilson 95%.')
p=D/'second_selection_protocol.json'
if not p.exists():p.write_text(json.dumps(rule,indent=2))
while True:
 rows={n:st('qualify','forecast',n,0,target) for n in CAND}
 if all(z['n']==target for z in rows.values()) and (D/'second_pack_parity.json').exists():break
 time.sleep(10)
selected=max(CAND,key=lambda n:rows[n]['win']-rows[n]['old'])
assert not list((D/'games/confirm2/formal_r2').glob('*/result.json'))
files=[*(D/'frozen/r2').glob('*.py'),*(D/'frozen/r2').glob('*.npz'),*(D/'frozen/r2').glob('*.json'),D/'second_selection_protocol.json',D/'clean_training.json',D/'release_reconstruction.json',D/'warmpool.py',D/'cycle.py',D/'confirm2.json',D/'confirm2_control_prereg.json',D/'second_pack_parity.json',*[O/n for n in ('candidate.py','forecast.py','lookahead.so','value.py','tree1.json','run.py','policy.py','coord.py','dispatch.py')]]
z=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),selected=selected,development=rows,policy_root='frozen/r2',baseline='forecast',condition='Three panels of 100 with draws as non-win; threshold >=80 and strict >80 shown separately.',seeds=[271110000,271111000,271112000],sha256={str(f.relative_to(D.parents[2])):hashlib.sha256(f.read_bytes()).hexdigest() for f in files});(D/'freeze_second.json').write_text(json.dumps(z,ensure_ascii=False,indent=2))
b=dict(workers=7,batches=[['confirm2',['formal_r2','forecast'],list(range(300))]]);(D/'warm_confirm2_final.json').write_text(json.dumps(b));print(z['selected'],rows,flush=True)
game=D.parents[2]/'SMAC_skills/sc2_skill_adapter/.venv/bin/python';subprocess.run([str(game),'warmpool.py','warm_confirm2_final.json'],cwd=D,check=True)
