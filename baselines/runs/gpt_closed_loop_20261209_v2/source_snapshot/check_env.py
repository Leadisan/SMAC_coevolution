import importlib,importlib.metadata,json,os,sys
from common import ROOT,PROJECT,file_hash,save

def check():
 out={'python':sys.version,'executable':sys.executable,'cuda_requested':False,'sc2_launched':False,'modules':{},'paths':{}}
 for name in ['torch','pysc2','s2clientprotocol','smacv2','numpy','scipy','yaml','sacred','gym','einops','tensorboard']:
  try:
   m=importlib.import_module(name); out['modules'][name]={'path':str(m.__file__),'version':getattr(m,'__version__',None),'ok':True}
  except Exception as e: out['modules'][name]={'ok':False,'error':type(e).__name__+': '+str(e)[:160]}
 for name,p in {'sc2':PROJECT/'StarCraftII/Versions/Base75689/SC2_x64','map':ROOT/'repos/smacv2/smacv2/env/starcraft2/maps/SMAC_Maps/32x32_flat.SC2Map'}.items():
  out['paths'][name]={'exists':p.exists(),'path':str(p),'sha256':file_hash(p) if p.is_file() else None}
 return out
if __name__=='__main__': print(json.dumps(check(),indent=2))
