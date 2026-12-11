"""Prespecify single-action replays for flip decomposition and sampled shared defeats."""
from pathlib import Path
from collections import defaultdict,Counter
from math import dist
import gzip,json
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]; ARCH=ROOT/'artifacts/dual_track_20261122/protoss'
NATIVE_RADIUS={4:1.,73:.5,74:.625}; WEAPON={4:7.,73:.1,74:6.}
DIR={2:(0,1),3:(0,-1),4:(1,0),5:(-1,0)}
def read(p):return json.loads(p.read_bytes())
def save(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=1)+'\n')
def load(row):
    with gzip.open((ARCH/row['result_path']).with_name('trace.jsonl.gz'),'rt') as f:return [json.loads(x) for x in f]
def gap(a,b,pos=None):
    return dist(pos or a[1],b[1])-WEAPON[a[0]]-NATIVE_RADIUS[a[0]]-NATIVE_RADIUS[b[0]]
def reverse_gap(foe,unit,landing):
    return dist(foe[1],landing)-WEAPON[foe[0]]-NATIVE_RADIUS[foe[0]]-NATIVE_RADIUS[unit[0]]
def get_rows():
    rows=defaultdict(dict)
    for row in read(ARCH/'attribution_rows.json'):rows[row['seed']][row['role']]=row
    return dict(rows)
def first_lost(t):
    for i,(b,a) in enumerate(zip(t,t[1:])):
        dead=sorted(set(b['allies'])-set(a['allies']))
        if dead:return i,dead
    return None,[]
def directed(t,mode):
    i,dead=first_lost(t)
    if i is None:return
    for j in range(max(0,i-3),i+1):
        r=t[j];us=r['allies'];foes=r['visible_enemies'];orders=r['actions']
        for victim in dead:
            u=us[victim];k=int(victim[1:])
            threats=[e for e,v in foes.items() if gap(v,u)<=.05]
            if not threats:continue
            if mode=='escape':
                def pressure(p):
                    gaps=[reverse_gap(v,u,p) for v in foes.values()]
                    return sum(g<=.05 for g in gaps), -min(gaps)
                cur=pressure(u[1])
                best=None;speed=1.125 if u[0]==4 else 1.477
                for act,(dx,dy) in DIR.items():
                    if not r['masks'][k][act] or act==orders[k]:continue
                    p=[u[1][0]+speed*dx,u[1][1]+speed*dy]
                    low=pressure(p)
                    if low[0]<cur[0] and (best is None or (low,act)<best):best=(low,act)
                if best is None:continue
                return dict(step=r['step'],actor=victim,victim=victim,threats=threats,old=orders[k],new=best[1],bound_target=None)
            choices=[]
            for a,b in us.items():
                ai=int(a[1:])
                if a==victim or b[4]>8:continue
                for e in threats:
                    cmd=6+int(e[1:]);enemy=foes[e]
                    if cmd==orders[ai] or not r['masks'][ai][cmd] or gap(b,enemy)>.05:continue
                    choices.append((enemy[2]+enemy[3],gap(b,enemy),a,e,cmd))
            if choices:
                _,_,a,e,cmd=min(choices)
                return dict(step=r['step'],actor=a,victim=victim,threats=threats,old=orders[int(a[1:])],new=cmd,bound_target=e)
def make():
    rows=get_rows();jobs=[];caps=Counter()
    for seed,arms in sorted(rows.items()):
        b,c=arms['baseline'],arms['both'];bt=load(b);ct=load(c)
        info=dict(seed=seed,split=b['split'],scene=int(Path(b['result_path']).parents[1].name),base=b['outcome'],combined=c['outcome'])
        if (b['outcome']=='win')!=(c['outcome']=='win'):
            k=next(i for i,(x,y) in enumerate(zip(bt,ct)) if x['actions']!=y['actions'])
            x,y=bt[k],ct[k];assert x['before']==y['before'] and all(u['actions']==v['actions'] and u['before']==v['before'] for u,v in zip(bt[:k],ct[:k]))
            a,=[i for i in range(5) if x['actions'][i]!=y['actions'][i]]
            j=dict(**info,step=k+1,actor=f'u{a}',old=x['actions'][a],new=y['actions'][a],reason='all_win_flips')
            jobs.extend([dict(j,mode='only'),dict(j,mode='omit')])
        if b['outcome']==c['outcome']=='loss':
            for mode in ('escape','cover'):
                change=directed(bt,mode)
                if change and caps[mode]<12:
                    caps[mode]+=1;jobs.append(dict(**info,**change,reason='shared_defeat_probe',mode=mode))
    control=[]
    for s in sorted({j['seed'] for j in jobs}):
        ref=next(j for j in jobs if j['seed']==s)
        control.append(dict(ref,mode='control'))
    save(HERE/'interventions.json',dict(selection='All 26 changes of win status: only the first different command under old policy or remove that one from combined. Shared defeats: first 12 seeds per mode with a legal pre-casualty option, within four decisions up to first observable friendly casualty. Escape reduces stationary-visible enemy geometrical coverage at estimated landing. Cover changes one ready helper to the lowest-health visible geometric threat in manual+native range. Victim identity known only after the fact. Controls rerun the entire old policy for every distinct seed.',cases=jobs+control))
    print(dict(Counter(j['mode'] for j in jobs+control)))
if __name__=='__main__':make()
