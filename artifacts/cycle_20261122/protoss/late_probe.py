from history import *
if __name__=='__main__':
 ss,arms,limit,w=sys.argv[1:];todo=[]
 for s in ss.split(','):
    archived_panel=s in ARCHIVE_SPLITS;dest='arch_'+s if archived_panel else s
    if archived_panel:native.write(native.manifest(dest),native.read(OLD/f'manifests/{s}.json'))
    for i in range(1,min(len(native.read(native.manifest(dest))['episodes']),int(limit))+1):
        g=archived(s,i,'expanded',True) if archived_panel else fetch(s,NONGIANT,i,True)
        if not g:continue
        _,r=g
        if any(len(x['allies'])<=2 and x['visible_enemies'] for x in r):todo.extend((dest,a,i) for a in arms.split(','))
 print('duel branches',len(todo),flush=True);run(todo,int(w))
