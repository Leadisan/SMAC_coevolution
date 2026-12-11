"""Replay both branches of a sample of development successes, harms and ties offline."""
from pathlib import Path
import sys,json,gzip,os,hashlib
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict,Counter
HERE=Path(__file__).resolve().parent;H=HERE.parents[1];ROOT=H.parents[1]
from importlib.util import spec_from_file_location,module_from_spec
sp=spec_from_file_location('turnover_postgame_observer',H/'opponent/watch.py');watch=module_from_spec(sp);sp.loader.exec_module(watch)
def read(p):return json.loads(p.read_text())
def sample():
    seen=set();data=defaultdict(list)
    for r in read(HERE/'matrix.json'):
        for a,p in r['paths'].items():
            if a=='control':continue
            z=r['outcomes'][a];tone='save' if r['outcome']!='win' and z=='win' else 'harm' if r['outcome']=='win' and z!='win' else 'tie'
            data[tone].append(dict(tone=tone,seed=r['seed'],arm=a,path=p,original=r['path'],anchor=r['anchor']))
    out=[]
    for group in ('save','harm','tie'):
        sel=sorted(data[group],key=lambda r:hashlib.sha256((r['arm']+str(r['seed'])).encode()).hexdigest())
        taken=0
        for pair in sel:
            if pair['seed'] in seen:continue
            seen.add(pair['seed']);out.append(pair);taken+=1
            if taken==10:break
    return out
def tasks():
    out=[]
    for r in sample():
        for key in ('original','path'):
            name='original' if key=='original' else r['arm']
            archive=HERE/'referee'/name
            p=archive/'labels'/f"{r['seed']}.json.gz"
            if not p.exists():out.append((archive,ROOT/r[key]))
    return out
def collect(group):
    os.environ['SC2PATH']=str(ROOT/'StarCraftII')
    if not watch.flags.FLAGS.is_parsed():watch.flags.FLAGS(['turnover-audit'])
    with watch.run_configs.get(version='4.10.0').start(want_rgb=False) as ctrl:
        for directory,p in group:
            watch.HERE=directory;(directory/'labels').mkdir(parents=True,exist_ok=True);watch.label(ctrl,p)
def evidence(r,name):
    with gzip.open(HERE/'referee'/name/'labels'/f"{r['seed']}.json.gz",'rt') as fd:pack=json.load(fd)
    with gzip.open(ROOT/pack['trace'],'rt') as fd:trace=list(map(json.loads,fd))
    b=r['anchor'];j0=b['step']-1;subject=b['vulnerable'];enemy=b['enemy'];spare=b['spare'];risk=b['next']
    jend=min(j0+8,len(trace)-1);first_order=pack['labels'][j0].get(enemy,[None,None])[0]
    death=next((j for j in range(j0+1,jend+1) if subject not in trace[j]['allies']),None)
    sel=None
    if death is not None:
        for j in range(death,jend+1):
            e=pack['labels'][j].get(enemy)
            if e and e[0]:sel=[j+1,e[0]];break
    def hp(frame,k):return sum(frame['allies'][k][2:4]) if k in frame['allies'] else 0.
    releases=[]
    for j in range(j0+1,jend+1):
        prev=pack['labels'][j-1].get(enemy);now=pack['labels'][j].get(enemy)
        if prev and now and now[1]>max(prev[1]-8,0)+.4:
            releases.append([j+1,now[0] if now[0]==prev[0] else None])
    last=trace[jend]
    return dict(entry_order=first_order,actual_target_was_subject=subject==first_order,
                observed_subject_death_step=death+1 if death is not None else None,
                after_death_observed_order=sel,switched_to_spare=bool(sel and sel[1]==spare),switched_to_risk=bool(sel and sel[1]==risk),
                observed_beats=jend-j0,shield_hp_spare=hp(last,spare),shield_hp_risk=hp(last,risk),enemy_cooldown_resets=releases)
def main():
    todo=tasks()
    if todo:
        with ProcessPoolExecutor(2) as pool:list(pool.map(collect,[todo[i:i+5] for i in range(0,len(todo),5)]))
    rows=[]
    for r in sample():rows.append({**r,'original_native':evidence(r,'original'),'alternative_native':evidence(r,r['arm'])})
    groups={}
    for tone in ('save','harm','tie'):
        q=[r for r in rows if r['tone']==tone]
        groups[tone]=dict(paired=len(q),target_was_bound=sum(x['original_native']['actual_target_was_subject'] for x in q),
                          subjects_died_both=sum(all(x[n]['observed_subject_death_step'] for n in ('alternative_native','original_native')) for x in q),
                          newly_took_over=sum((not x['original_native']['switched_to_spare']) and x['alternative_native']['switched_to_spare'] for x in q),
                          lost_takeover=sum(x['original_native']['switched_to_spare'] and not x['alternative_native']['switched_to_spare'] for x in q))
    (HERE/'mechanism.json').write_text(json.dumps(dict(groups=groups,rows=rows),indent=1));print(groups,flush=True)
if __name__=='__main__':main()
