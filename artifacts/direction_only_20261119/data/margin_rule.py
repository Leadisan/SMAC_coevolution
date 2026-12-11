"""Deployable margin tie-break on all fully sampled development direction opportunities."""
import json
import numpy as np
from short_steps import HERE,held,read
from clear_route import evaluate


def run(complete=True):
    files=sorted((HERE/'shards').glob('*.gz'))+sorted((HERE/'expansion/shards').glob('*.gz')); assert not complete or len(files)==472
    rows=[]; es={}
    for f in files:
        s=read(f)
        if s.get('whole_scene') is False:continue
        for w in s['opportunities']:
            u=w['inputs']; m=u['margins']; pr=u['projected']; ref=w['strong']; labels=w['branches'];tied=[a for a in w['lower'] if pr[str(a)]==pr[str(ref)]]
            picked=ref
            if all(m[str(a)] is not None for a in tied):
                picked=max(tied,key=lambda a:(round(m[str(a)],8),w['base_logits'][a],-a))
            b,alt=labels[str(ref)],labels[str(picked)]
            rows.append(dict(seed=s['seed'],step=w['step'],changed=picked!=ref,base=b,alt=alt))
            if picked!=ref and b['joint']!=alt['joint']:
                typ=('held' if held(s['seed']) else 'fit')+('_rescued' if alt['joint'] else '_lost');eg=es.setdefault(typ,[])
                if len(eg)<3:
                    case={str(a):dict(margin=m[str(a)],coverage=pr[str(a)],**{k:labels[str(a)][k] for k in ('actual','returned','alive4','hp4','outcome')}) for a in (ref,picked)}
                    eg.append(dict(seed=s['seed'],step=w['step'],strong=ref,picked=picked,details=case))
    stats={}
    for k,ss in [('all',rows),('fit',[r for r in rows if not held(r['seed'])]),('validation',[r for r in rows if held(r['seed'])])]:
        stats[k]=dict(all=evaluate(ss),changed=evaluate([r for r in ss if r['changed']]))
    o=dict(scope='Paired native development outcomes only; all primary and only fully sampled expansion scenes. Keep lowest predicted exposure, use the largest continuous current public range margin instead of binary range retention and frozen walker tie-break. Unknown original target geometry keeps the previous choice.',results=stats,examples=es)
    if complete:
        with (HERE/'margin_rule.json').open('x') as f:json.dump(o,f,indent=2);f.write('\n')
    for k,ss in stats.items():print(k,ss['changed']['counts'],ss['all']['contrasts']['joint'])
    return o

if __name__=='__main__':
    import sys
    run(len(sys.argv)==1)
