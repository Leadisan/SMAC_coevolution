import json,time,hashlib
from analyze import HERE
from audit import measure
from confirmed_report import main
from crossing_audit import info
from summarize_lower import write
while not all(len(list((HERE/'games/testD'/a).glob('*/result.json')))==300 for a in ('screen_snipe','split_new')):time.sleep(14)
freeze=json.loads((HERE/'freeze_R4.json').read_text())
assert all(hashlib.sha256((HERE/f).read_bytes()).hexdigest()==h for f,h in freeze['sha256'].items())
measure('testD','screen_snipe','split_new');info();write();main()
