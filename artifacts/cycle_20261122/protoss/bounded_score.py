from audit import *
from bounded_team import accept
from teamwork import scattered
def evaluate(s):
 m=native.read(native.manifest(s));rs=[]
 for i,ep in enumerate(m['episodes'],1):
    b=fetch(s,'protected_quorum',i,True)
    if not b:continue
    be,bt=b;ag=list(bt[0]['allies'].values());team=[v[0] for v in ag];wide=scattered(team,team.count(74),[v[1] for v in ag]);arm='lure_pulse' if wide else 'wave_press';z=fetch(s,arm,i,True)
    if not z:continue
    ze,zt=z;choose=False
    for orig,new in zip(bt,zt):
        assert orig['before']==new['before']
        if orig['actions']!=new['actions']:
            choose=accept(arm,orig,orig['actions'],new['actions'],new['tactic']);break
    win=(ze if choose else be)['outcome']=='win';base=be['outcome']=='win';rs.append(dict(i=i,arm=arm,accept=choose,g=int(win)-int(base)))
 return rs
if __name__=='__main__':
 for s in sys.argv[1].split(','):
    rr=evaluate(s);print(s,len(rr),sum(r['accept'] for r in rr),[r for r in rr if r['g']])
