"""As each complete panel arrives, verify its locks, score matched whole games, then render all results."""
import time,hashlib,json,subprocess,sys
from audit_results import compare
from summary import P
from terminal_effects import study
def available(stage,arms,n):
    return all(len(list((P/'games'/stage/a).glob('*/result.json')))==n for a in arms)
def check_lock(stage):
    v=json.loads((P/(stage+'_lock.json')).read_text())
    for name,digest in v['sources'].items():
        assert hashlib.sha256((P/name).read_bytes()).hexdigest()==digest,(stage,name)
    manifest=P/'panels'/(stage+'.json')
    expected=v.get('panel_sha') or v.get('panel_sha256') or v['panel']['sha'];assert hashlib.sha256(manifest.read_bytes()).hexdigest()==expected
if __name__=='__main__':
    pending={'H1':'gate','H2':'protect','H3':'champ'};ends=False
    while pending or not ends:
        for st,a in list(pending.items()):
            if available(st,['base',a],300):
                check_lock(st)
                ret=compare(st,a,'base',list(range(1,301)))
                print(st,a,dict(ret['stats']['all']),flush=True);del pending[st]
        if not ends and available('D2',['gate','solo','pair'],64):
            r={a:study(a,k,64) for a,k in [('solo',1),('pair',2)]}
            (P/'D2_endgame_64.json').write_text(json.dumps(r,indent=2));ends=True
            print('D2 endgames',[(a,dict(v['stats'])) for a,v in r.items()],flush=True)
        if pending or not ends:time.sleep(25)
    subprocess.run([sys.executable,str(P/'render_report.py')],check=True)
    print('Report complete',flush=True)
