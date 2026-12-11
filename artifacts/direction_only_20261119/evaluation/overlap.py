"""Cross-check actual training additions against every prospective evaluation split."""
from layout import HERE,ROOT,STUDY,read,sha


def checked():
    def collect(m):return ({e['sc2_seed'] for e in m['episodes']},{e['sha256'] for e in m['episodes']})
    def validate(m, seen):
        a,b=collect(m); assert len(a)==len(b)==len(m['episodes'])
        assert not((seen[0]&a) or (seen[1]&b)),m['seed'];seen[0].update(a);seen[1].update(b)
    history=read(HERE/'protocol.json')['historical_keys']; hs,hc=set(),set()
    for key,d in history.items():
        f=ROOT/key;assert sha(f)==d
        s,c=collect(read(f));hs.update(s);hc.update(c)
    src={}; eval_seen=(hs.copy(),hc.copy())
    for f in sorted((HERE/'manifests').glob('*.json')):
        m=read(f);validate(m,eval_seen);src[str(f.relative_to(ROOT))]=sha(f)
    for f in sorted((STUDY/'data').rglob('manifest.json')):
        m=read(f)
        if not isinstance(m,dict) or 'episodes' not in m:continue
        if 'episode_config' not in m['episodes'][0]:continue
        assert m['seed'] not in {85100000} and not 85200000<=m['seed']<86000000
        validate(m,eval_seen);src[str(f.relative_to(ROOT))]=sha(f)
    return src

if __name__=='__main__':
    print('distinct eval and training manifests',list(checked()))
