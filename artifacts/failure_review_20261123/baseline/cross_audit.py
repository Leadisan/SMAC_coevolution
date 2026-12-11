"""Reconcile native matched opening replays and paired outcomes across controller generations."""
import gzip
import hashlib
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
from panel_audit import BASE, PRE, OLD, LATEST, HERE, ROOT, read, receipt, write

def trace(folder):
    return gzip.decompress((folder / "trace.jsonl.gz").read_bytes())

def exact_test(a, b):
    n = a + b
    return min(1, 2 * sum(math.comb(n,k) for k in range(min(a,b)+1)) / 2**n)

def outcome_counts(rows, key):
    c = Counter(r[key] for r in rows)
    return {v:c[v] for v in ["win","loss","draw"]}

def paired_summary(rows):
    gain = sum(r["old"]!="win" and r["current"]=="win" for r in rows)
    cost = sum(r["old"]=="win" and r["current"]!="win" for r in rows)
    return {"n":len(rows),"old":outcome_counts(rows,"old"),"current":outcome_counts(rows,"current"),
            "old_nonwin_to_current_win":gain,"old_win_to_current_nonwin":cost,
            "gain_minus_cost":gain-cost,"exact_two_sided_mcnemar_p":exact_test(gain,cost),
            "different_action_sequences":sum(r["first_different_action"] is not None for r in rows),
            "transition_counts":dict(Counter(r['old']+"->"+r['current'] for r in rows))}

def compare_repeated_h3(rows):
    receipts=[]
    for r in rows:
        old,p=receipt(OLD,r['split'],BASE,r['index']);new,q=receipt(HERE,r['split'],BASE,r['index'])
        x=old['episode'];y=new['episode'];a=trace(p);b=trace(q)
        same_start=x['sc2_seed']==y['sc2_seed'] and x['scenario_sha256']==y['scenario_sha256'] and x['initial_state_sha256']==y['initial_state_sha256']
        fields = ('outcome','steps','info','reward','complete','balance_audit','invocations')
        same_terminal=all(x[k]==y[k] for k in fields)
        if a==b:
            same_action=True
            steps=a.count(b'\n')
        else:
            ac=[json.loads(line)['actions'] for line in a.splitlines()]
            bc=[json.loads(line)['actions'] for line in b.splitlines()]
            same_action=ac==bc
            steps=len(ac)
        receipts.append({'seed':r['seed'],'index':r['index'],'opening_match':same_start,
                         'terminal_match':same_terminal,'outcome':y['outcome'],'full_trace_bytes_match':a==b,
                         'all_actions_match':same_action,'steps':steps,'commands':steps*5,
                         'archived_trace_sha256_uncompressed':hashlib.sha256(a).hexdigest(),
                         'rerun_trace_sha256_uncompressed':hashlib.sha256(b).hexdigest(),
                         'archived_trace':str((p/'trace.jsonl.gz').relative_to(ROOT)),
                         'rerun_trace':str((q/'trace.jsonl.gz').relative_to(ROOT))})
    write('replayed_h3_cases.json',receipts)
    summary={'n':len(receipts),
             **{k:sum(r[k] for r in receipts) for k in ('opening_match','terminal_match','full_trace_bytes_match','all_actions_match','steps','commands')},
             'outcomes':outcome_counts(receipts,'outcome')}
    write('replayed_h3_summary.json',summary)
    print('native historical replication',summary,flush=True)
    return summary

def cross(panel, rows, pre_root, base_root):
    cases=[]
    for r in rows:
        s=r['split'];i=r['index']
        old,p=receipt(pre_root,s,PRE,i);current,q=receipt(base_root,s,BASE,i)
        e=old['episode'];f=current['episode']
        assert old['manifest_sha']==current['manifest_sha']
        assert all(e[k]==f[k] for k in ('sc2_seed','scenario_sha256','initial_state_sha256'))
        assert e['sc2_seed']==r['seed']
        at=trace(p).splitlines();bt=trace(q).splitlines()
        first=None
        for aa,bb in zip(at,bt):
            a=json.loads(aa);b=json.loads(bb)
            if a['actions']!=b['actions']:
                first=a['step'];assert a['step']==b['step']
                assert all(a[k]==b[k] for k in ('allies','visible_enemies','before','masks'))
                break
        if first is None:
            assert len(at)==len(bt) and e['outcome']==f['outcome']
        cases.append({'panel':panel,'seed':r['seed'],'index':i,'split':s,'colossus_present':r['giant'],'layout':r['shape'],
                      'old':e['outcome'],'current':f['outcome'],'first_different_action':first,
                      'old_trace':str((p/'trace.jsonl.gz').relative_to(ROOT)),
                      'current_trace':str((q/'trace.jsonl.gz').relative_to(ROOT))})
    return cases

if __name__=='__main__':
    stages=sys.argv[1:]
    rows=read(HERE/'baseline_rows.json')
    if not stages or 'replication' in stages: compare_repeated_h3(rows['P3'])
    if not stages or 'cross' in stages:
        x=cross('P3',rows['P3'],OLD,OLD);y=cross('latest',rows['latest'],HERE,LATEST)
        write('paired_controller_cases.json',x+y)
        z={p:{'all':paired_summary(cases),
              'giant':paired_summary([r for r in cases if r['colossus_present']]),
              'no_giant':paired_summary([r for r in cases if not r['colossus_present']])}
              for p,cases in [('P3',x),('latest',y)]}
        rng=random.Random(261237)
        sample=lambda cases:[int(t['current']=='win')-int(t['old']=='win') for t in cases]
        a,b=sample(x),sample(y)
        paired_diffs=[[],[],[]]
        for _ in range(20000):
            ah=sum(rng.choices(a,k=len(a)))*100/len(a)
            bh=sum(rng.choices(b,k=len(b)))*100/len(b)
            for v,draws in zip((ah,bh,bh-ah),paired_diffs):
                draws.append(v)
        cis=[(sorted(t)[499],sorted(t)[19499]) for t in paired_diffs]
        z['paired_effect_bootstrap']={'unit':'opening, resample each panel independently; within-opening pair retained',
                                     'replicates':20000,'seed':261237,
                                     'old_panel_pp_ci':cis[0],'latest_panel_pp_ci':cis[1],
                                     'latest_minus_old_advantage_pp':100*(sum(b)/len(b)-sum(a)/len(a)),
                                     'latest_minus_old_advantage_pp_ci':cis[2]}
        write('paired_controllers.json',z)
        print(json.dumps(z,ensure_ascii=False),flush=True)
