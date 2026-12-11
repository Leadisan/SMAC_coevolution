from pathlib import Path
import json,sys,subprocess,time,collections
HERE=Path(__file__).resolve().parent;H=HERE.parent
sys.path.insert(0,str(H/'trials'));import run
def main():
    cfg=run.n.read(run.n.manifest('train1'))['env_args'];panels=[]
    taken=set();scenes=set()
    for p in (H/'trials/manifests').glob('*.json'):
        if p.name.startswith('validopponent'):continue
        for ep in run.n.read(p)['episodes']:taken.add(ep['sc2_seed']);scenes.add(ep['sha256'])
    arms=['shot_history_safe','observe_target','observe_clock','observe_both','observe_both_half']
    for i in range(3):
        name='validopponent'+str(i+1);panels.append(name);m=run.generate_manifest(cfg,32,296160000+1000*i);run.validate_manifest(m)
        for e in m['episodes']:
            assert e['sc2_seed'] not in taken and e['sha256'] not in scenes
            taken.add(e['sc2_seed']);scenes.add(e['sha256'])
        run.n.write(run.n.manifest(name),m)
    for a in arms[1:]:
        run.register(a,HERE/'duplex.py',a,[HERE/'clock.npz',HERE/'weights.json',HERE/'clock_head.py',HERE/'tracker.py',H/'trials/clock/policy.py',H/'trials/clock/clock_model.so'])
    lock_path=H/'trials/freezes/opponent_screen_1.json'
    if not lock_path.exists():
        subprocess.run([sys.executable,H/'trials/run.py','freeze','opponent_screen_1',','.join(panels),','.join(arms)],check=True)
    for attempt in range(3):
        try:run.play(panels,arms,max(1,4-attempt),1,32,'opponent_screen_1');break
        except Exception:
            if attempt==2:raise
            time.sleep(5)
    import compare
    results={}
    for a in arms[1:]:
        d=compare.audit(panels,arms[0],a)
        run.n.write(HERE/(a+'_pairs.json'),d)
        results[a]={'total':d['total'],'panels':d['splits']}
    run.n.write(HERE/'validation.json',results)
if __name__=='__main__':main()
