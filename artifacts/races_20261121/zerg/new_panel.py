from run import *
if __name__=='__main__':
    name,n,seed=sys.argv[1:];assert name.startswith('dev') or name.startswith('test')
    cfg=load_config(5,'zerg');cfg['unit_balance']='native';m=generate_manifest(cfg,int(n),int(seed));validate_manifest(m)
    dest=manifest(name)
    if dest.exists():assert m==read(dest)
    else:put(dest,m)
