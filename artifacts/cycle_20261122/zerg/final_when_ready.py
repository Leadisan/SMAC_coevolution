from formal_audit import *
import time
split,arm=sys.argv[1:3]
while len(list((D/'games'/split/arm).glob('*/result.json')))<300 or len(list((D/'games'/split/'forecast').glob('*/result.json')))<300:time.sleep(15)
out=audit(split,arm,'forecast');p=D/f'{split}_{arm}_audit.json';p.write_text(json.dumps(out,indent=2));print(out['total'],out['panels'],flush=True)
