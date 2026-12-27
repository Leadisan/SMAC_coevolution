"""Post-report integrity checks for P7, including all relative links and sealed stages."""
import re,hashlib
from pathlib import Path
from replicate7 import P,Y,Z,read
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def links(path):
    for href in re.findall(r'\]\(([^)]+)\)',path.read_text()):
        if '://' in href or href.startswith('#'):continue
        assert (path.parent/href.split('#')[0]).exists(),(path,href)
for root,code in [(Y,P.parent/'craft_p7'),(Z,P.parent/'smac_p7')]:
    for f in [code/'README.md',root/'REPORT.md',root/'TABLES.md']:links(f)
    for f in root.glob('*.sha256'):
        for line in f.read_text().splitlines():
            h,p=line.split(maxsplit=1)
            assert sha(Path(p))==h,p
    for f in [root/'logs/final.exit',*list((root/'logs').glob('*.exit'))]:assert f.read_text().strip()=='0',f
    seal=read(root/'sealed.json')
    assert seal['analysis']==sha(root/'analysis.sha256') and seal['requests']==sha(root/'requests.json')
    for k,v in seal['stages'].items():assert sha(root/(k+'.json'))==v,k
    costs=read(root/'costs.json')
    assert costs['unique']==len(read(root/'requests.json'))==(288 if root==Y else 72)
    for arm,c in costs['per_arm'].items():assert c['calls']==3*c['teams']
    print(root.name,'verified',len(seal['stages']),'stages',costs['unique'],'distinct requests')
