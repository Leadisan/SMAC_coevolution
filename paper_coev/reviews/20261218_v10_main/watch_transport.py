"""Local recovery for this run only, external to the locked experiment."""
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RUN=ROOT/'paper_coev/runs/bicoskill_v10_1m_s3100'
def log(*args):print(time.strftime('%Y-%m-%d %H:%M:%S %z'),*args,flush=True)
def available():
    for port in (7897,17897):
        # These are the two existing local SSH proxy endpoints. Never send credentials to the probe.
        url=f'http://127.0.0.1:{port}'
        p=subprocess.run(['curl','-q','--max-time','8','--proxy',url,'--silent','-o','/dev/null','-w','%{http_code}',
                          'https://chatgpt.com/backend-api/codex/models'],text=True,capture_output=True)
        if p.returncode==0 and p.stdout in ('401','200'):return url
    return None
def failed_route():
    # Only recover the documented network interruption. Do not retry invalid answers or scoring errors.
    lines=(RUN/'main.log').read_text().splitlines()
    m=re.search('RuntimeError: No validated inference for ([a-z0-9_]+); no fallback','\n'.join(lines[-10:]))
    if not m or (RUN/'test_lock.json').exists():return False
    folder=RUN/'calls'/m.group(1)
    if (folder/'accepted.json').exists():return False
    bad=sorted(folder.glob('attempt_*/events.jsonl'),key=lambda f:int(f.parent.name.split('_')[-1]))[-6:]
    return len(bad)==6 and all('workspace routing discovery failed' in path.read_text() for path in bad)
def main():
    singleton=(HERE/'watch.lock').open('a')
    fcntl.flock(singleton,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.chdir(ROOT)
    log('monitoring',RUN)
    restarts=0
    while True:
        code=(RUN/'main.exit').read_text().strip()
        if code in ('','running'):
            time.sleep(45)
            continue
        if code=='0':
            log('main completed, running independent checks')
            subprocess.run([sys.executable,'-B',str(HERE/'recheck.py')],check=True)
            log('independent checks passed')
            return
        if not failed_route() or restarts>=4:raise RuntimeError('Check main.log before further recovery')
        log('waiting for existing local proxy')
        while not (url:=available()):time.sleep(60)
        env=os.environ.copy()
        for key in ('http_proxy','https_proxy','all_proxy'):
            env[key]=env[key.upper()]=url
        restarts+=1
        log('resuming using same configuration and original study file hashes',restarts)
        result=subprocess.run(['bash','paper_coev/coev_v10/main.sh'],env=env)
        log('supervised process returned',result.returncode)
        time.sleep(60)
if __name__=='__main__':main()
