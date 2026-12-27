"""Post-hoc development probe. Use the same version and same assignment in each pair."""
import hashlib
from check_rosters import X,HERE,read,roster,tel,pairs,Counter,json

def pairdata(tag_a,tag_b,n):
    def get(tag):
        assert '_dev_' in tag
        j=X/'jobs'/tag
        assert read(j/'job.json')['kind']=='dev'
        f=j/'result.json'
        assert read(j/'ok.json')['sha']==hashlib.sha256(f.read_bytes()).hexdigest()
        return read(f)['episodes']
    a,b=get(tag_a),get(tag_b)
    assert n==len(a)==len(b)
    return list(pairs(a,b))
def key(e,style):
    t=tel(e)
    if style=='global':return 'all'
    if style=='cell':return t['opening_cell']
    assert style=='roster'
    types=t['trace'][0]['types']
    assert t['trace'][0]['t']==0 and len(types)==5
    return t['opening_cell']+'_'+roster([('stalker','zealot','colossus')[i] for i in types])
def main():
    by={}
    details={}
    for d in sorted(X.glob('seeds/s*/decisions')):
        for i in (1,2,3):
            k=f'r{i}'
            a=read(d/f'full_{k}_card.json')
            c,z=a['card'],a['cost']
            exp=pairdata(z['probes'][c['chosen']],z['probes']['parent'],192)
            unit=pairdata(z['unit']['new'],z['unit']['parent'],128)
            assert not set(x['case_id'] for x,y in exp)&set(x['case_id'] for x,y in unit)
            name=d.parent.name+'_'+k
            details[name]={}
            row=by.setdefault(k,Counter())
            row['tasks']+=1
            for style in ('global','cell','roster'):
                votes=Counter()
                probe=Counter()
                for x,y in exp:
                    assert key(x,style)==key(y,style)
                    votes[key(x,style)]+=x['won']-y['won']
                for x,y in unit:
                    assert key(x,style)==key(y,style)
                    probe[key(x,style)]+=x['won']-y['won']
                both=sum(v>0 for v in votes.values()) and sum(v<0 for v in votes.values())
                row[style+'_mixed']+=int(bool(both))
                positive=[g for g in votes if votes[g]>0]
                row[style+'_positive']+=len(positive)
                row[style+'_positive_again']+=sum(probe[g]>0 for g in positive)
                row[style+'_reversed']+=sum(probe[g]<0 for g in positive)
                row[style+'_absent']+=sum(g not in probe for g in positive)
                row[style+'_exp_net']+=sum(votes[g] for g in positive)
                row[style+'_unit_net']+=sum(probe[g] for g in positive)
                details[name][style]=dict(exp=votes,unit=probe)
            for e,j in [('exp',exp),('unit',unit)]:
                row[e+'_n']+=len(j)
                row[e+'_always_new']+=sum(x['won'] for x,y in j)
                row[e+'_parent']+=sum(y['won'] for x,y in j)
    for k,v in by.items():
        print(k,v['exp_always_new']-v['exp_parent'],v['unit_always_new']-v['unit_parent'],[(s,v[s+'_exp_net'],v[s+'_unit_net'],v[s+'_mixed'],v[s+'_positive'],v[s+'_positive_again'],v[s+'_reversed']) for s in ('global','cell','roster')])
    (HERE/'route_dev.json').write_text(json.dumps(dict(summary=by,details=details),indent=2)+'\n')
if __name__=='__main__':main()
