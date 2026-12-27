"""Read only accepted development requests and paired development episodes."""
import orjson
from collections import Counter
from pathlib import Path
import json
from paper_coev.coev_v14.common import DIR,sha,digest,STARTS
from paper_coev.coev_v14.contracts import executable
from paper_coev.coev_v14.evidence import pairs

def read(p):
    return orjson.loads(p.read_bytes())

def call(label):
    d=DIR/'calls'/label
    a=read(d/'accepted.json')
    m=read(d/a['attempt']/'result.json')
    assert m['prompt_sha256']==sha(d/a['attempt']/'prompt.txt')
    assert m['model_requested']==a['model_requested']=='gpt-6.3-astra'
    assert m['effort']==a['effort']=='high' and a['answer']==read(d/a['attempt']/'response.json')
    return a

def fetch(t):
    assert '_dev_' in t
    d=DIR/'jobs'/t
    j=read(d/'job.json')
    assert j['kind']=='dev'
    assert read(d/'ok.json')==dict(job=digest(j),code=0,sha=sha(d/'result.json'))
    return read(d/'result.json')

def compare(s):
    label=f'demand_s{s}_adaptive_2'
    d=DIR/'seeds'/f's{s}'/'decisions'
    p=read(d/'after_opening.json')
    review,draft,final=[call(prefix+label) for prefix in ('survey_','draft_','')]
    tasks=final['answer']
    assert tasks==p['menu']
    history=draft['answer']
    stats=Counter()
    info={}
    for n,t in tasks.items():
        # Match proposals by topic. In seed 7400 the same two named skills swapped slots.
        prior=('b' if n=='a' else 'a') if s==7400 else n
        if s==7400:assert t['name']==history[prior]['name']
        changes=[field for field in executable(t) if t[field]!=history[prior][field]]
        changed=all(executable(t)!=executable(old) for old in history.values())
        assert changed==bool(changes)
        stats.update(changes)
        stats['changed']+=changed
        rr=p['validation']['replay'][n]
        stats['at_least_eight']+=rr['skills']['2']['games']>=8
        stats['all_starts']+=rr['skills']['2']['games']==192
        info[n]=dict(prior=prior,changes=changes,original=history[prior]['name'],name=t['name'],
                     prior_sampler=history[prior]['sample'],sampler=t['sample'],count=rr['skills']['2']['games'],
                     metric=t['metric'],reward=t['reward'])
    tokens=[z['usage']['input_tokens'] for z in (review,draft,final)]
    return dict(tokens=tokens,requests=review['answer']['requests'],info=info,stats=stats)

def case():
    d=DIR/'seeds/s7400/decisions'
    i=read(d/'initial.json')
    out=dict(release=i['diagnosis']['opportunities']['release_by_type']['stalker'])
    old,new=[fetch(i['sources'][n]) for n in ('base','incumbent')]
    for idx in [110,111,124,139]:
        a,b=old['episodes'][idx],new['episodes'][idx]
        assert a['case_id']==b['case_id'] and a['initial_state_hash']==b['initial_state_hash']
        x,y=[r['planner_telemetry']['trace'] for r in (a,b)]
        diff=next((u['step'] for u,v in zip(x,y) if u['commands']!=v['commands']),None)
        out[str(idx)]=dict(old=a['won'],new=b['won'],first_change=diff,
                           frames=[{k:v[k] for k in ['step','hp','commands','legal','roles','joint']}
                                   for v in y[15:18]])
    tasks=read(d/'after_opening.json')['menu']
    decision=call('continue_deploy_s7400_D_2')['answer']
    files={}
    for f in (DIR/'jobs').glob('s7400_dev_pilot2_128_*/job.json'):
        j=read(f)
        if not any(q['skill']=='1' for q in j['plan']):continue
        if '2' not in j['lib']:files['ref']=j['tag']
        for n,t in tasks.items():
            if j['lib'].get('2',{}).get('task')==t:files[n]=j['tag']
    ref=fetch(files['ref'])
    out['trials']=dict(jobs=files,decision=decision,base_wins=ref['wins'])
    for n in 'ab':
        m=pairs(fetch(files[n]),ref,skill='2',metric=tasks[n]['metric'])
        out['trials'][n]=dict(m['groups']['all'],local=m['active_unit'])
    return out

if __name__=='__main__':
    rows={str(s):compare(s) for s in STARTS}
    totals=sum([q['stats'] for q in rows.values()],Counter())
    example=case()
    obj=dict(rows=rows,totals=totals,example=example)
    Path(__file__).with_name('audit.json').write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
    print(totals)
    print(example['trials']['b'])
    for i in [110,111,124,139]:
        q=example[str(i)]
        print(i,q['old'],q['new'],q['first_change'],[(f['step'],f['hp'][1:3],f['commands'],f['joint']) for f in q['frames']])
