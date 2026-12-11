import sys,os,json,time,random
from pathlib import Path
HERE=Path(__file__).resolve().parent
S=HERE.parent;H=S.parents[1];ROOT=H.parents[1];BASE='shot_history_safe';ARM='transferred_tree'
sys.path.insert(0,str(H/'trials'))
import run
n=run.n;n.HERE=run.HERE=run.runner.HERE=HERE;os.environ['TMPDIR']=str(HERE/'tmp')
def main():
    for name in ('tmp','manifests','arms','games'):(HERE/name).mkdir(exist_ok=True)
    for s in ('valid1','valid2','valid3'):n.write(n.manifest(s),n.read(S/'manifests'/(s+'.json')))
    n.write(n.arm_path(BASE),n.read(H/'trials/arms'/(BASE+'.json')))
    lock=n.read(n.arm_path(BASE));lock['module']=str((HERE/'controller.py').relative_to(ROOT));lock['variant']=ARM
    for p in (HERE/'controller.py',S/'tree.json',S/'recovery.py',S.parent/'conditional/choices.py'):lock['sources'].update(n.frozen(p))
    n.write(n.arm_path(ARM),lock);n.verify(lock['sources'])
    fixed=dict(arms={a:n.sha(n.arm_path(a)) for a in (BASE,ARM)},panels={s:n.sha(n.manifest(s)) for s in ('valid1','valid2','valid3')},tree=n.sha(S/'tree.json'),preregistered=n.sha(HERE/'preregistration.md'))
    n.write(HERE/'freezes/transfer.json',fixed)
    for attempt in range(3):
        try:run.play(['valid1','valid2','valid3'],[BASE,ARM],max(1,3-attempt),1,40,'transfer');break
        except Exception:
            if attempt==2:raise
            time.sleep(4)
    old=n.read(S/'validation_games.json');rows=[]
    for r in old:
        s,i=r['split'],r['scene'];entry={'seed':r['seed'],'split':s,'old_p0':r['outcome'],'old_p1':r['arms']['learned']['outcome']}
        for a,k in ((BASE,'new_p0'),(ARM,'new_p1')):
            d=n.home(s,a,i);m=n.read(d/'complete.json');p=d/str(m['attempt'])/'result.json';nr=n.read(p);e=nr['episode']
            assert n.sha(p)==m['result'] and e['sc2_seed']==r['seed'] and e['initial_state_sha256']==r['initial']
            entry[k]=e['outcome'];entry[k+'_path']=str(p.relative_to(ROOT))
        rows.append(entry)
    effects=lambda row:(int(row['new_p1']=='win')-int(row['new_p0']=='win'))-(int(row['old_p1']=='win')-int(row['old_p0']=='win'))
    rng=random.Random(296442);groups=[[r for r in rows if r['split']==s] for s in ('valid1','valid2','valid3')]
    boots=sorted(sum(effects(rng.choice(g)) for g in groups for _ in g)/120 for i in range(3000))
    scores={k:sum(r[k]=='win' for r in rows) for k in ('old_p0','old_p1','new_p0','new_p1')}
    paired={}
    for label in ('old','new'):
        paired[label]={'rescues':sum(r[label+'_p1']=='win' and r[label+'_p0']!='win' for r in rows),'costs':sum(r[label+'_p1']!='win' and r[label+'_p0']=='win' for r in rows)}
    n.write(HERE/'results.json',dict(n=len(rows),wins=scores,paired=paired,interaction=sum(effects(r) for r in rows)/120,bootstrap95=[boots[75],boots[-76]],rows=rows));print(scores,paired)
if __name__=='__main__':main()
