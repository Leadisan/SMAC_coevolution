import time
from factorial import contrasts,append_report
from audit import HERE
if __name__=='__main__':
    while len(list((HERE/'games').glob('Confirm*/*/*/result.json')))<1200:
        f=HERE/'attribution.log'
        if f.exists() and 'concurrent.futures.process._RemoteTraceback' in f.read_text(errors='replace')[-16000:]:
            raise SystemExit('attribution worker failed')
        time.sleep(5)
    contrasts();append_report()
