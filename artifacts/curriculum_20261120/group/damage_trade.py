"""Report both sides of the group exchange and a ratio of sums on matched, triggered windows."""
from collections import Counter
from native_groups import HERE,read,write
from fit_groups import metric
import sys
def one(phase,k,arm):
    out={key:Counter() for key in ['original','candidate']}; active=0
    for path in sorted((HERE/'games'/phase/str(k)).glob('*/'+arm+'/result.json')):
        b=path.parents[1]/'base/result.json'
        if phase=='relay2dev':b=HERE/'games/dev/2'/path.parents[1].name/'base/result.json'
        orig,alt=read(b),read(path)
        if orig['start'] is None:continue
        n=min(len(orig['measure']),len(alt['measure']))-1
        active+=1
        for name,r in [('original',orig),('candidate',alt)]:
            v=metric(r,n)
            for field in ['given','taken','net','core_loss','front_loss','primary_loss']:
                out[name][field]+=v[field]
    for name,c in out.items():
        c['enemy_loss_per_own_loss']=round(c['given']/c['taken'],4) if c['taken'] else None
    return {'triggered_common_windows':active,**out}
if __name__=='__main__':
    phases=sys.argv[1:]
    for ph in phases:
        sizes=range(2,6) if ph=='confirm' else [4] if ph=='scale' else [2]
        data={k:one(ph,k,'tree' if ph in ('confirm','scale') else 'guarded') for k in sizes}
        write(HERE/(ph+'_exchange_totals.json'),data)
        print(ph,{k:(v['original']['enemy_loss_per_own_loss'],v['candidate']['enemy_loss_per_own_loss']) for k,v in data.items()})
