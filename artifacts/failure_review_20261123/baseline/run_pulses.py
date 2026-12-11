"""Pin one-step interventions for diagnostic latest-panel pairs; no training or deployment."""
import gzip
import json
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from replay_cross import BASE, HERE, ROOT, setup, runner, batch
from cross_audit import receipt, read, write, trace, LATEST

native=runner.native

def prepare():
    setup()
    rows=[r for r in read(HERE/'paired_controller_cases.json')
          if r['panel']=='latest' and (r['old']=='win')!=(r['current']=='win')]
    spec={}
    for r in rows:
        state='pulse_'+r['split']+'_'+str(r['index'])
        step=r['first_different_action']
        def on_action(k):
            with gzip.open(ROOT/r[k],'rt') as f:
                return next(a for l in f if (a:=json.loads(l))['step']==step)
        a=on_action('old_trace');b=on_action('current_trace')
        assert a['before']==b['before'] and a['masks']==b['masks'] and a['allies']==b['allies']
        spec[state]={'step':step,'baseline_actions':b['actions'],'old_actions':a['actions'],'before':a['before'],
                     'old':r['old'],'current':r['current'],'split':r['split'],'index':r['index'],'seed':r['seed']}
    native.write(HERE/'pulse_contract.json',{'scope':'Diagnostic selection after labels: all 40 latest cases where substituting the entire controller changed whether it won. Replay current controller, replace only the first differing joint command by previous-controller command, then resume same current controller with its actual internal history. No feedback from terminal results to production policy.', 'cases':spec})
    for arm,case in spec.items():
        files=dict(native.read(native.arm_path(BASE))['sources'])
        for filename in ('pulse_contract.json','one_beat_policy.py'):files.update(native.frozen(HERE/filename))
        native.write(native.arm_path(arm),dict(module=str((HERE/'one_beat_policy.py').relative_to(ROOT)),variant=arm,sources=files))
    return [(case['split'],arm,case['index']) for arm,case in spec.items()]

def inspect():
    cases=read(HERE/'pulse_contract.json')['cases']
    output=[]
    for arm,c in cases.items():
        s=c['split'];i=c['index'];result,d=receipt(HERE,s,arm,i);baseline,e=receipt(LATEST,s,BASE,i)
        a=trace(d).splitlines();b=trace(e).splitlines();idx=c['step']-1
        assert a[:idx]==b[:idx]
        ar=json.loads(a[idx]);br=json.loads(b[idx])
        for k in ('step','before','allies','visible_enemies','masks','p0','skill','owner','target','tactic'):
            assert ar[k]==br[k]
        assert ar['actions']==c['old_actions'] and br['actions']==c['baseline_actions']
        assert result['episode']['initial_state_sha256']==baseline['episode']['initial_state_sha256']
        output.append({**c,'pulse':result['episode']['outcome'],'steps':result['episode']['steps'],
                       'actor_ids':[f'u{j}' for j,(u,v) in enumerate(zip(ar['actions'],br['actions'])) if u!=v],
                       'trace':str((d/'trace.jsonl.gz').relative_to(ROOT))})
    from collections import Counter
    count=dict(Counter(r['old']+' -> '+r['current']+' -> '+r['pulse'] for r in output))
    write('single_beat_effects.json',{'per_case':output,'counts_old_current_pulse':count})
    print(count,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='run':
        jobs=prepare()
        with ProcessPoolExecutor(max_workers=6) as pool:
            for n in pool.map(batch,[jobs[i:i+4] for i in range(0,len(jobs),4)]):pass
        inspect()
    elif sys.argv[1]=='inspect':inspect()
