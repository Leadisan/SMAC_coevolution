"""One-time evaluation scheduling update after strict paired parity and before planning."""
from pathlib import Path
import datetime
import hashlib
import json
import shutil

G=Path("paper_coev/coev_v15_gpt")
O=Path("paper_coev/runs/bicoskill_v15_gpt")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
proof=O/"seed_8100/batch_check/parity.json"
check=json.loads(proof.read_text())
assert not check["differences"] and check["strict_restart"] and check["n"]==120
assert not list(O.glob("seed_*/calls/*")) and not (O/"sealed.json").exists()
before=O/"design_before_batch_eval.json"
assert not before.exists()
p=G/"run_v15.py"
s=p.read_text().replace("from paper_coev.coev_v71.run_v71_1m import DisjointPortLedgerEnv, _next_ledger_dir",
    "from paper_coev.coev_v71.run_v71_1m import _next_ledger_dir\nfrom .batches import LedgerBatches as DisjointPortLedgerEnv")
s=s.replace("from paper_coev.coev_v9.paired import Pool","from .batches import SixBatches as Pool")
s=s.replace("spread_melee_heavy","spread_melee")
s=s[:s.index("def cmd_report(")]+'''def cmd_report(seeds: Sequence[int], root: Path = STUDY_ROOT):
    from .report import make_report
    return make_report()


'''+s[s.index("def main()"):]
sup=G/"supervise.py"
t=sup.read_text().replace('BASE/"run_v15.py", BASE/"upper.py", BASE/"job.sh",','''BASE/"run_v15.py", BASE/"upper.py", BASE/"job.sh", BASE/"batches.py",
             BASE.parent/"coev_v9/paired.py", BASE/"report.py", BASE/"diagnostic.py",''')
t=t.replace('    require(read(new)==st,"K0 drift")','    require(read(k/"reviewed.json")["state_sha"]==sha(new),"K0 drift")')
t=t.replace('    if not (k/"state.json").exists():','    if not (k/"state.json").exists() or not (LOG/f"build_k0_s{s}.exit").exists() or (LOG/f"build_k0_s{s}.exit").read_text().strip()!="0":')
compile(s,str(p),"exec")
compile(t,str(sup),"exec")
shutil.copy2(O/"design.json",before)
shutil.copy2(p,Path(__file__).with_name("run_before_batches.py.txt"))
p.write_text(s)
sup.write_text(t)
record=json.loads(before.read_text())
for f in [p,G/"batches.py",G.parent/"coev_v9/paired.py",G/"report.py",G/"diagnostic.py"]:
    record["hashes"][str(f)]=sha(f)
record["batch_update"]=dict(at=datetime.datetime.now().astimezone().isoformat(),previous_design_sha=sha(before),
       proof_sha=sha(proof),note="After K0 use strict seeded batched restarts. Checked K0 8100 on all 120 dev openings incl. actions and telemetry. Prompt example uses the actual enum spread_melee. CLI report uses paired, clustered post-seal reader. No evaluations returned to training from the pilot.")
(O/"design.json").write_text(json.dumps(record,sort_keys=True,indent=2))
