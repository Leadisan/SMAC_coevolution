"""Freeze the development-only decision, flag unsupported witness before independent evaluation."""
import json
from pathlib import Path
from freeze_improve import digest, parse_result
folder = Path(__file__).resolve().parent/'deploy'
data = json.loads((folder/'evidence.json').read_text())
model = parse_result(folder)
p1 = data['cards']['injured_revised']
expected = {'rule_wins':data['rule_wins'], 'revised_injured_opportunity':p1['opportunity'], 'revised_injured_return':p1['return']}
verified = expected == model.get('witness') and all(model.get(k) in ('injured','old') for k in ('parent','control','revised'))
record = dict(status='frozen',model='glm-5.3',audited_witness=verified,expected_witness=expected,
              frozen_gate={k:model[k] if verified else 'injured' for k in ('parent','control','revised')},
              fallback='retain human P1 on all engines if factual witness or schema fails',
              model_response=model, prompt_sha256=digest(folder/'prompt.txt'),evidence_sha256=digest(folder/'evidence.json'),response_sha256=digest(folder/'client.json'))
target = folder/'frozen.json'
temp = folder/'frozen.pending.json'
temp.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
temp.rename(target)
