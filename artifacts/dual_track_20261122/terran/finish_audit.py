import time
from audit import HERE,run
from audit_binding import main as check_bindings
from report import main as report
if __name__=='__main__':
    while len(list((HERE/'games').glob('Confirm*/*/*/result.json')))<600:
        log=HERE/'confirmation.log'
        if log.exists() and 'concurrent.futures.process._RemoteTraceback' in log.read_text(errors='replace')[-20000:]:
            raise SystemExit('SC2 run reported an error')
        time.sleep(5)
    run('confirmation')
    check_bindings()
    report()
