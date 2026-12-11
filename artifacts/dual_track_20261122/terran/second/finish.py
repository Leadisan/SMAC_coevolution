import time
from audit_round import HERE,audit
from verify_splits import main as verify
from write_result import main as report
if __name__=='__main__':
    for name,expected,pattern in [('development',88,'Opportunity/*/*/result.json'),('fresh',72,'Fresh*/*/*/result.json')]:
        while len(list((HERE/'games').glob(pattern)))<expected:
            log=HERE/('development.log' if name=='development' else 'fresh.log')
            if log.exists() and 'concurrent.futures.process._RemoteTraceback' in log.read_text(errors='replace')[-20000:]:raise SystemExit('worker failed')
            time.sleep(1)
        audit(name)
    verify();report()
