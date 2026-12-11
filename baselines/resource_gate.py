"""Never mistake a sandbox's private process namespace for an idle host."""
import os,json,fcntl
from pathlib import Path

def active_experiments():
 # Requires the host namespace; fail closed if only the command sandbox is visible.
 processes=[]
 for p in Path('/proc').iterdir():
  if not p.name.isdigit() or int(p.name)==os.getpid(): continue
  try:
   cmd=(p/'cmdline').read_bytes().decode(errors='replace').split('\0')
  except (FileNotFoundError,PermissionError,ProcessLookupError): continue
  if not cmd: continue
  # Avoid matching our shell parent whose command text mentions these filenames.
  executable=Path(cmd[0]).name
  if ('python' in executable and any('l13_' in x for x in cmd[1:3])) or executable=='SC2_x64':
   processes.append({'pid':int(p.name),'executable':executable,'script':next((Path(x).name for x in cmd[1:3] if 'l13_' in x),'SC2')})
 count=sum(p.name.isdigit() for p in Path('/proc').iterdir())
 return {'process_namespace_count':count,'host_visibility':count>50,'active':processes}

_lease=None
def require_idle(allow_concurrent_cpu=False):
 global _lease
 state=active_experiments()
 if not state['host_visibility']: raise RuntimeError('host process namespace unavailable; cannot certify idle')
 if state['active'] and not allow_concurrent_cpu: raise RuntimeError('L-13/SC2 active; use the explicit single-CPU concurrent experiment mode only when authorized')
 if allow_concurrent_cpu:
  cores=os.cpu_count();load=os.getloadavg()[0]
  memory=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
  if memory<4*1024**3 or load>cores*.95:raise RuntimeError('insufficient CPU/memory headroom for concurrent experiment')
  state.update(mode='one_sequential_CPU_SC2',cpu_cores=cores,load_1m=load,available_memory_bytes=memory,gpu_allowed=False)
 _lease=(Path(__file__).parent/'.native_experiment.lock').open('a')
 fcntl.flock(_lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
 return state
if __name__=='__main__': print(json.dumps(active_experiments(),indent=2))
