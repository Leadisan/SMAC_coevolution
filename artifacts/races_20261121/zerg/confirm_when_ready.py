"""Validate each frozen full panel as soon as both native arms and replay hashes are present."""
import time,json
from pathlib import Path
from audit import measure
from analyze import HERE
from confirmed_report import main
from summarize_lower import write
pairs=[('testB','tree1','forecast'),('testC','forecast','screen_snipe')]
while pairs:
    for s,a,b in list(pairs):
        if all(len(list((HERE/'games'/s/arm).glob('*/result.json')))==300 for arm in (a,b)):
            freeze=json.loads((HERE/('freeze_R2.json' if s=='testB' else 'freeze_R3.json')).read_text())
            import hashlib
            assert all(hashlib.sha256((HERE/f).read_bytes()).hexdigest()==h for f,h in freeze['sha256'].items())
            measure(s,a,b);main();write();pairs.remove((s,a,b));print(s,'audited',flush=True)
    if pairs:time.sleep(12)
