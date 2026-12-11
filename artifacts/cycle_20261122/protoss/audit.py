from history import *
from collections import Counter
from math import comb

def compare(s,arm,base=NONGIANT,full=False):
    m=native.read(native.manifest(s));cases=[]
    for i,ep in enumerate(m['episodes'],1):
        candidate=fetch(s,arm,i,full)
        if candidate is None:continue
        control=archived(s.removeprefix('arch_'),i,'expanded' if base==NONGIANT else 'original',full) if s.startswith('arch_') and base in (BASE,NONGIANT) else fetch(s,base,i,full)
        if control is None:continue
        extra={}
        if full:
            candidate,ct=candidate;control,bt=control
            for j,(x,y) in enumerate(zip(ct,bt)):
                assert all(x[k]==y[k] for k in ('before','masks','p0','allies','visible_enemies'))
                if x['actions']!=y['actions']:break
            else:
                assert candidate['outcome']==control['outcome'] and len(ct)==len(bt);j=None
            if j is not None:
                actors=[a for a in y['allies'] if x['actions'][int(a[1:])]!=y['actions'][int(a[1:])]];end=min(j+4,len(ct)-1,len(bt)-1);diff=lambda r:sum(v[2]+v[3] for v in r['allies'].values());
                def shot(rows):return sum(rows[t+1]['allies'][a][4]>max(0,rows[t]['allies'][a][4]-8)+.5 for t in range(j,end) for a in actors if a in rows[t]['allies'] and a in rows[t+1]['allies'])
                extra=dict(step=j+1,bound={a:{'type':x['allies'][a][0],'health_shield':round(sum(x['allies'][a][2:4]),2),'cd':x['allies'][a][4],'old':y['actions'][int(a[1:])],'new':x['actions'][int(a[1:])]} for a in actors},ally_hp_delta4=round(diff(ct[end])-diff(bt[end]),2),old_shots4=shot(bt),new_shots4=shot(ct),hint=x.get('tactic'))
        assert candidate['initial_state_sha256']==control['initial_state_sha256'] and candidate['sc2_seed']==control['sc2_seed']==ep['sc2_seed'] and candidate['scenario_sha256']==control['scenario_sha256']==ep['sha256']
        cases.append(dict(i=i,seed=ep['sc2_seed'],base=control['outcome'],candidate=candidate['outcome'],**extra))
    g=sum(c['candidate']=='win' and c['base']!='win' for c in cases);l=sum(c['candidate']!='win' and c['base']=='win' for c in cases);return dict(n=len(cases),base=sum(c['base']=='win' for c in cases),win=sum(c['candidate']=='win' for c in cases),gains=g,losses=l,draws=sum(c['candidate']=='draw' for c in cases),p=min(1,2*sum(comb(g+l,j) for j in range(min(g,l)+1))/2**(g+l)),changed=sum('step' in c for c in cases) if full else None,cases=cases)
if __name__=='__main__':
 full=sys.argv[1]=='full';s,arms,base=sys.argv[2:]
 for n in s.split(','):
  for a in arms.split(','):
    z=compare(n,a,base,full);print(n,a,*(z[k] for k in ['n','base','win','gains','losses','draws','changed']))
    if full:(HERE/'reports'/f'{n}_{a}_vs_{base}.json').write_text(json.dumps(z,separators=(',',':'))+'\n')
