"""Post-hoc recipient-resolved eligibility. This cannot replace the precommitted team first-entry test."""
from core import *
from transfer import signals,blank
import csv,collections
def run():
    z=list(csv.DictReader((Z/'chronology.csv').open(encoding='utf-8-sig')))
    rows=[]
    for s in SEEDS:
        d=Z/'held'/str(s);plan=read(path(s)/'B.plan.json');h=plan['invent']
        src=read(d/'BB.json')['episodes']
        def eligibility(key):
            file=d/(key+'.npz')
            with np.load(file)as f:q={k:f[k]for k in f.files}
            _,_,ev,_=signals(h,q['o'],q['av'],q['prev'],q['t'],q['lead'],blank())
            var=ev[0][...,1]
            return [var[q['ep']==i]for i in range(TEST)]
        old=eligibility('only_old');none=eligibility('minusPD')
        for row in [v for v in z if int(v['s'])==s]:
            j=int(row['layout'])-IDFIRST;main=src[j]['slot']
            pre=set(json.loads(row['P_agents']));post=set(json.loads(row['D_agents']))
            pt=int(row['P_diff']);dt=int(row['D_diff'])
            def first(a):return int(np.flatnonzero(a)[0])if a.any()else -1
            assert first(old[j].any(1))==int(row['G_with']) and first(none[j].any(1))==int(row['G_without'])
            if int(row['strict_chain']):assert pre==post=={main}
            cond=0<=pt<dt and pre.isdisjoint(post) and int(row['P_paired'])and int(row['D_paired'])
            opened=[];earlier=[]
            for a in sorted(post):
                ti=first(old[j][:,a]);other=first(none[j][:,a])
                if cond and pt<ti<=dt:
                    if other==-1:opened.append(a)
                    elif other>dt:earlier.append(a)
            rows.append({**row,'lead':main,'different_ordered':int(bool(cond)),'G_new_recipient':str(opened),
                    'G_earlier_recipient':str(earlier),'recipient_open':int(bool(opened)), 'recipient_earlier':int(bool(earlier))})
    with (Z/'recipient.csv').open('w',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for name in ['strict_chain','different_ordered','recipient_open','recipient_earlier']:
        a=[r for r in rows if int(r[name])]
        print(name,len(a),collections.Counter(int(r['BB'])-int(r['old']) for r in a))
        if name.startswith('recipient'):
            for x in a:
                if x['BB']!=x['old']:print(x['s'],x['layout'],x['P_agents'],x['D_agents'],x['P_diff'],x['D_diff'],x['BB'],x['old'])
if __name__=='__main__':run()
