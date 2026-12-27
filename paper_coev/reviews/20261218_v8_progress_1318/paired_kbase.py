"""Check only complete development panels on disk. Run with PYTHONPATH=. at RSI-STAR root."""
from pathlib import Path
from collections import Counter
from statistics import mean
import json,time
from paper_coev.protocol import assert_paired
from paper_coev.coev_v61.contracts_v61 import opening_cell_from_label
from paper_coev.coev_v52b.stats import compare
from paper_coev.coev_v5.protocol_v5 import sha
D=Path(__file__).resolve().parent
R=D.parents[1]/'runs'/'bicoskill_v8_1m_s2000'
S=R/'stage1_kbase'
def read(f):return json.loads(f.read_text())
out={'time':time.strftime('%F %T %z')}
for name,panel in [('exp','dev_explore_150'),('conf','dev_confirm_150')]:
    path=S/'kbase_eval'/f'{name}_kbase_default.json'
    if not path.exists():continue
    a=read(path)
    assert a['panel_sha256']==read(R/'protocol.json')['panels'][panel]
    assert a['n']==len(a['episodes'])==150 and a['wins']==sum(a['outcomes'])
    assert a['outcomes']==[int(e['won']) for e in a['episodes']]
    tel=[e['planner_telemetry'] for e in a['episodes']]
    assert all(sum(t['skill_step_counts'].values())==t['total_alive_agent_steps'] for t in tel)
    row=out[panel]=dict(wins=a['wins'],n=a['n'],sha=sha(path),parallel=round(mean(t['parallel_group_rate'] for t in tel),4),episodes_with_parallel=sum(t['parallel_group_steps']>0 for t in tel),episodes_with_reentry_at_least=sum(max(t['skill_invocation_counts'].values())>5 for t in tel),steps=dict(sum((Counter(t['skill_step_counts']) for t in tel),Counter())))
    counts={}
    for ep in a["episodes"]:
        c=opening_cell_from_label(ep["opening_regime"])
        cell=counts.setdefault(c,dict(n=0,wins=0,losses=0))
        cell["n"]+=1
        cell["wins"]+=int(ep["won"])
        cell["losses"]+=int(not ep["won"])
    row["opening_cells"]=counts
    for base,p in [('primitive_default',S/'primitives_eval'/f'{name}_prim_default.json'),('kbase_focus_only',S/'kbase_eval'/f'{name}_kbase_focus_only.json')]:
        if not p.exists():continue
        b=read(p)
        assert_paired(a,b)
        row[base]=dict(wins=b['wins'],sha=sha(p),vs=compare(a['outcomes'],b['outcomes']))
print(json.dumps(out,ensure_ascii=False,indent=2))
(D/'paired_kbase.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
