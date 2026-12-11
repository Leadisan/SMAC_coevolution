import time
from pathlib import Path
from confirm import confirm
from summary import P
while any(len(list((P/'games'/('A'+str(k))/'enroll_roster1').glob('*/result.json')))<100 for k in range(1,4)):time.sleep(10)
confirm('A','enroll_roster1')
