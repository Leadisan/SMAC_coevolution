"""Public SMAC Protoss trace/observation conversions shared by training and deployment."""
from pathlib import Path
import math,sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];OLD=ROOT/'artifacts/races_20261121/protoss';SPEC=OLD.parent/'specialist'
sys.path.insert(0,str(OLD));sys.path.insert(0,str(SPEC))
import expanded_switch,giant_cover_switch
from micro import tools,public,hp,idx,dist,reach
from group_policy import to_row
RADIUS={4:1.,73:.5,74:.625};RANGE={4:7.,73:.1,74:6.};PERIOD={4:24.,73:19.,74:30.};SPEED={4:1.125,73:1.125,74:1.477};DELTA={2:(0,1),3:(0,-1),4:(1,0),5:(-1,0)}
def damage(u,v):
 t=u[0];k=v[0];raw=16 if t==73 else (13+5*(k!=73) if t==74 else 20+10*(k==73));return raw-(0 if v[3]>0 else 1 if t==74 else 2)
def gap(u,v):return math.dist(u[1],v[1])-RANGE[u[0]]-RADIUS[u[0]]-RADIUS[v[0]]
def legal(row,a,e):return bool(row['masks'][idx(a)][6+idx(e)] and gap(row['allies'][a],row['visible_enemies'][e])<=.001)
def total(v):return v[2]+v[3]
