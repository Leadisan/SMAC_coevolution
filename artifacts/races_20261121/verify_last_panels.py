"""Verify additional independently frozen successors without mixing their references."""
from pathlib import Path
import json
import sys
import time
from audit_release import HERE,score
if __name__=='__main__':
    name,old,new=sys.argv[1:]
    a,b=HERE/old,HERE/new
    def count(p):
        pat='*/completion.json' if p.parts[-4] in ('protoss','specialist') else '*/result.json'
        return len(list(p.glob(pat)))
    while min(count(a),count(b))<300:time.sleep(15)
    r=score(name,a,b);out=HERE/'audited'/(name+'.json')
    out.write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps(r))
