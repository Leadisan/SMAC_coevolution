import json,sys,math
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
PARENT=HERE.parent;sys.path.insert(0,str(PARENT))
from audit import compare,sha,read,get_trace,firing_proxy,result_type
from features import action_target,in_range
import experiment  # Adds the frozen native controller and its dependencies to the module path.
from second_lane import choose

def dump(name,data):(HERE/name).write_text(json.dumps(data,indent=2,ensure_ascii=False))
def post(tr,k,a,b,e):
    def state(j):
        f=tr[j];v=f['enemies'].get(e)
        def can(u):
            if not v or u not in f['allies']:return False
            return bool(f['masks'][int(u[1:])][6+int(e[1:])] and in_range(f['allies'][u],v))
        def ready(u):
            return can(u) and f['allies'][u][3]<=8
        return [can(a),can(b),ready(a),ready(b)]
    def threats(frame):
        u=frame['allies'].get(a)
        if not u:return None
        return {t for t,v in frame['enemies'].items() if v[0]!=54 and in_range(v,u)}
    cur=tr[k];end=min(len(tr)-1,k+4)
    if k==end: return {'observed_next':False}
    nex=tr[k+1];u=nex['allies'].get(a);series=[state(j) for j in range(k+1,end+1)]
    return dict(observed_next=True,helper_moved=u is not None and math.dist(cur['allies'][a][1],u[1])>.2,
        new_threats=None if not u else sorted(threats(nex)-threats(cur)),
        next_helper_legal=series[0][0],next_both_legal=all(series[0][:2]),
        four_both_ready=any(all(x[2:]) for x in series),
        four_helper_bound_target_release=sum(action_target(tr[j]['actions'][int(a[1:])])==e and firing_proxy(tr,j,a) is True
               for j in range(k,end) if a in tr[j]['allies']),
        four_helper_any_release=sum(firing_proxy(tr,j,a) is True for j in range(k,end) if a in tr[j]['allies']),
        four_team_health=round(sum(u[2] for u in tr[end]['allies'].values()),3))
def summarize(rows):
    altered=[r for r in rows if r['difference']]
    visible=[r for r in altered if all(r[b]['observed_next'] for b in ['old','new'])]
    local={}
    for name in ['helper_moved','next_helper_legal','next_both_legal','four_both_ready','four_helper_bound_target_release','four_helper_any_release']:
        local[name]=[sum(r[b][name] for r in visible) for b in ('old','new')]
    g=sum(r['old_outcome']!='win' and r['new_outcome']=='win' for r in rows)
    l=sum(r['old_outcome']=='win' and r['new_outcome']!='win' for r in rows)
    return dict(n=len(rows),before=sum(r['old_outcome']=='win' for r in rows),after=sum(r['new_outcome']=='win' for r in rows),
         changed=len(altered),altered_nonwins=sum(r['old_outcome']!='win' for r in altered),rescued=g,lost=l,
         observed_following_frame=len(visible),local=local,
         changed_before_or_at_observed_first_loss=sum(r['before_or_at_observed_first_loss'] is True for r in altered),
         changed_no_observed_first_loss=sum(r['before_or_at_observed_first_loss'] is None for r in altered),
         changed_after_first_loss=sum(r['before_or_at_observed_first_loss'] is False for r in altered),
         new_exposure_counts=[sum(bool(r[b]['new_threats']) for r in visible) for b in ['old','new']])
def audit(kind):
    panel_names=['Opportunity'] if kind=='development' else ['Fresh1','Fresh2','Fresh3']
    sources={r['seed']:r for r in read(HERE/'development_scan.json')}
    rows=[];results=[]
    for stage in panel_names:
        m=read(HERE/'panels'/(stage+'.json'))
        for i,ep in enumerate(m['episodes'],1):
            traces=[];vals=[]
            for arm in ['join_line','second_lane']:
                d=HERE/'games'/stage/arm/f'{i:03}';r=read(d/'result.json');tr=get_trace(d/'trace.json.gz')
                assert r['seed']==ep['sc2_seed'] and r['scenario']==ep['sha256']
                assert r['trace_sha']==sha(d/'trace.json.gz') and r['replay_sha']==sha(d/'episode.SC2Replay')
                assert r['source']==read(HERE/'locks'/(arm+'.json'))
                assert not r['errors'] and all(all(mask[a] for mask,a in zip(w['masks'],w['actions'])) for w in tr)
                rows.append(dict(arm=arm,seed=r['seed'],outcome=result_type(r['outcome']),initial=r['initial'],scenario=r['scenario'],split=stage,result_path=str((d/'result.json').relative_to(HERE))))
                traces.append(tr);vals.append(r)
            base,alt=traces;br,nr=vals;assert br['initial']==nr['initial']
            dv=compare(base,alt)
            if not dv:assert br['outcome']==nr['outcome']
            rec=dict(split=stage,seed=br['seed'],old_outcome=result_type(br['outcome']),new_outcome=result_type(nr['outcome']),difference=dv)
            if kind=='development':
                old=sources[br['seed']];reference=Path(old['source'])
                assert br['initial']==read(reference/'result.json')['initial'] and compare(base,get_trace(reference/'trace.json.gz')) is None
                assert dv and dv['step']==old['opportunity']['step']
            if dv:
                k=dv['step']-1
                a,b,e,mv=choose(base[k],base[k]['actions'])
                assert len(dv['actors'])==1 and dv['actors'][0]==a and dv['new_orders'][int(a[1:])]==mv
                cas=next((j for j in range(len(base)-1) if base[j]['allies'].keys()-base[j+1]['allies'].keys()),None)
                rec.update(actor=a,partner=b,target=e,first_observed_casualty=None if cas is None else cas+1,
                           before_or_at_observed_first_loss=None if cas is None else k<=cas,old=post(base,k,a,b,e),new=post(alt,k,a,b,e))
            results.append(rec)
    dump(kind+'_rows.json',rows);dump(kind+'_pairs.json',results)
    out={'all':summarize(results),'by_group':{s:summarize([r for r in results if r['split']==s]) for s in panel_names}}
    dump(kind+'_summary.json',out)
    print(kind,out['all'])
if __name__=='__main__':audit(sys.argv[1])
