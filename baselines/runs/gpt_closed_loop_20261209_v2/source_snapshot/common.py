"""Independent experiment utilities. Never mutate the legacy experiment tree."""
import hashlib,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent

def canonical(x): return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def digest(x): return hashlib.sha256(canonical(x).encode()).hexdigest()
def file_hash(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
 p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f: json.dump(x,f,indent=2,allow_nan=False); f.write('\n')
def runtime_env():
 e=os.environ.copy()
 e.pop('L13_TAG',None)
 e.update(PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',SC2PATH=str(PROJECT/'StarCraftII'),TMPDIR=str(ROOT/'.tmp_g12'),XDG_CACHE_HOME=str(ROOT/'.cache'),WANDB_MODE='disabled',NO_PROXY='localhost,127.0.0.1,::1',no_proxy='localhost,127.0.0.1,::1')
 return e
