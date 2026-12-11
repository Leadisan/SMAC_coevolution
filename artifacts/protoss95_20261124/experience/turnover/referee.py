"""Audit enemy reacquisition in saved development observer labels; game policy cannot load these labels."""
from collections import Counter
import gzip,json,math
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
LABEL=HERE.parents[1]/'opponent/labels'
def read(p):
    with gzip.open(p,'rt') as fd:return json.load(fd)
def life(u):return u[2]+u[3]
def frac(u):return life(u)/{73:150,74:160,4:350}[u[0]]
def main():
    counts=Counter();examples=[];per_ep={}
    for p in sorted(LABEL.glob('*.json.gz')):
        d=read(p);trace=ROOT/d['trace']
        with gzip.open(trace,'rt') as fd:frames=list(map(json.loads,fd))
        assert len(frames)==len(d['labels'])
        r=json.loads(trace.with_name('result.json').read_text());ep=r['episode'];assert d['seed']==ep['sc2_seed']
        stats=Counter()
        for j,(f,g) in enumerate(zip(frames,frames[1:])):
            deceased=set(f['allies'])-set(g['allies'])
            if not deceased or len(g['allies'])<2:continue
            for e,(old_t,_) in d['labels'][j].items():
                if old_t not in deceased:continue
                stats['target_died']+=1
                selected=None
                for k in range(j+1,min(j+5,len(frames))):
                    if e not in d['labels'][k]:break
                    target=d['labels'][k][e][0]
                    if target in g['allies']:selected=(k,target);break
                if not selected:continue
                k,t=selected
                foes=f['visible_enemies'];q=foes[e][1]
                survivors=[a for a in f['allies'] if a in g['allies']]
                nearest=min(survivors,key=lambda a:(math.dist(q,f['allies'][a][1]),a))
                if t not in f['allies']:continue
                stats['reacquired']+=1;stats['next_beat']+=int(k==j+1)
                stats['nearest_predeath']+=int(nearest==t)
                curr=frames[k];v=curr['visible_enemies'][e];others=curr['allies']
                if not others:continue
                effective=min(math.dist(v[1],u[1]) for u in others.values())
                stats['nearest_observed_on_reacquire']+=int(math.dist(v[1],others[t][1])<=effective+.05)
                unit=f['allies'][t];dist=math.dist(q,unit[1])
                alternatives=[a for a in survivors if a!=t and frac(f['allies'][a])>frac(unit)+.18 and math.dist(q,f['allies'][a][1])<=dist+3.]
                stats['fragile_w_spare']+=int(bool(alternatives))
                if alternatives:
                    examples.append(dict(seed=d['seed'],path=str(trace.relative_to(ROOT)),outcome=ep['outcome'],death_step=f['step'],enemy=e,deceased=old_t,new=t,first_reacquire=frames[k]['step'],new_fraction=round(frac(unit),3),eligible=alternatives))
        per_ep[d['seed']]=dict(stats);counts.update(stats)
    out=dict(episodes=len(per_ep),enemy_casualty_events=dict(counts),games_with_fragile_spare=sum(v.get('fragile_w_spare',0)>0 for v in per_ep.values()),examples=examples,per_game=per_ep)
    (HERE/'observer_audit.json').write_text(json.dumps(out,indent=1));print(out['episodes'],counts,out['games_with_fragile_spare'])
if __name__=='__main__':main()
