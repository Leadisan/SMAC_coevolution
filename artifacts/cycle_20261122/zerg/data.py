import json,gzip,hashlib,math
from pathlib import Path
from collections import Counter
D=Path(__file__).resolve().parent
O=D.parents[1]/'races_20261121/zerg'
def read(p):return json.loads(p.read_text())
def get(s,a,root=D):return {int(p.parent.name):read(p) for p in (root/'games'/s/a).glob('*/result.json')}
def trace(s,a,i,root=D):return json.load(gzip.open(root/'games'/s/a/f'{i:03d}'/'trace.gz','rt'))
def st(s,a,b,start=0,end=10000):
 x,y=get(s,a),get(s,b);idx=set(x)&set(y)&set(range(start,end))
 base=sum(x[i]['outcome']=='win' for i in idx);win=sum(y[i]['outcome']=='win' for i in idx);gain=sum(x[i]['outcome']!='win' and y[i]['outcome']=='win' for i in idx);loss=sum(x[i]['outcome']=='win' and y[i]['outcome']!='win' for i in idx)
 return dict(n=len(idx),old=base,win=win,gain=gain,loss=loss)
if __name__=='__main__':
 import sys
 s=sys.argv[1];a=sys.argv[2];print({p.name:st(s,a,p.name) for p in (D/'games'/s).iterdir()})
