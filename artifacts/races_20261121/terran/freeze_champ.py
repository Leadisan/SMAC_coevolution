"""Pin all local source and parameter dependencies before H3 outcomes."""
from summary import P
from hashlib import sha256
import ast,json
hashfile=lambda f:sha256(f.read_bytes()).hexdigest()
params=json.loads((P/'champ_model.json').read_text())
stack=['run','champ',*params['leaves'].values()]
src=set()
while stack:
    key=stack.pop();file=P/(key+'.py')
    if file.name in src or not file.exists():continue
    src.add(file.name)
    for node in ast.walk(ast.parse(file.read_text())):
        if isinstance(node,ast.ImportFrom):stack.append(node.module or '')
        if isinstance(node,ast.Import):stack.extend([v.name for v in node.names])
for file in ['tracker_model.json','champ_model.json','protocol.json','locks/champ.json']:src.add(file)
record=dict(arm='champ',selection='Only D1/D2/D3/D4 game evidence or offline development replay labels entered fitting; fresh H3. Four deployment leaves chosen using own initial layout and own medical roster. Control original adapter.',panel='H3',n=300,panel_sha=hashfile(P/'panels/H3.json'),sources={name:hashfile(P/name) for name in sorted(src)},target='point >0.85 and Wilson95; two-sided exact paired whole-game difference vs existing profile')
path=P/'H3_lock.json'
if path.exists():assert json.loads(path.read_text())==record
else:path.write_text(json.dumps(record,indent=2))
