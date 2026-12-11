import sys,os,json
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(BASE))
from common import runtime_env,save
from resource_gate import require_idle
from skill_ppo import load
from ood_benchmark import panel
from independent_game_eval import evaluate_fresh
os.environ.update(runtime_env());require_idle(True)
root=BASE/'runs/gpt_closed_loop_20261209_v2';out=root/'reset_probe';out.mkdir()
plan=json.loads((root/'plan0.json').read_text());rows=[]
for name in ('round0','feedback_guidance'):
 rows.append(evaluate_fresh(load(root/name/'policy.pt'),plan,panel('protoss','main_test',3),out/name))
same=[a['initial_state_hash']==b['initial_state_hash'] for a,b in zip(rows[0]['episodes'],rows[1]['episodes'])]
save(out/'result.json',{'paired_initial_states_equal':same});print('initial state equality',same,flush=True)
assert all(same)
