"""Select at most one of two development-stage fixes before running its D3 games."""
from pathlib import Path
import sys
import evaluate as ev
from evaluate import HERE,home,pins,read,sha,utc,write

def preregister():
    write(HERE/'screen_protocol.json',dict(utc=utc(),followup=sha(HERE/'protocol.json'),
        arms=['melee_contact','urgent_guard'],selector='Allow at most these two new implementations. If no actionable GLM correction appears, restrict to melee_contact. To reach D3 require strictly positive net wins both in D1+D2 and in C. Choose greatest combined net gain, tie goes to melee_contact. D3 baseline only before selecting. The single frozen finalist can reach fresh E/F only by the additional original development gate.',
        source=pins(Path(__file__).resolve())))

def decide(arms):
    spec=read(HERE/'screen_protocol.json');given=arms.split(',')
    assert set(given).issubset(spec['arms']) and 'melee_contact' in given
    assert not any((HERE/'games'/'D3'/a).exists() for a in spec['arms'])
    evidence=[];snap={}
    for a in given:
        parts=[HERE/'reports'/a/f'{s}.json' for s in ('D1','D2','C')]
        rows=[read(x) for x in parts];v=[rows[0]['net']+rows[1]['net'],rows[2]['net']]
        evidence.append(dict(arm=a,net_D1_D2=v[0],net_C=v[1],net=sum(v),eligible=min(v)>0))
        snap.update(pins(*parts,ev.arm_path(a)))
    eligible=[x for x in evidence if x['eligible']]
    winner=max(eligible,key=lambda x:(x['net'],x['arm']=='melee_contact'))['arm'] if eligible else None
    write(HERE/'screen_decision.json',dict(utc=utc(),rows=evidence,selected=winner,hashes=snap,protocol=sha(HERE/'screen_protocol.json')))
    print('Screen decision',winner,evidence,flush=True)

def queue_d3(arm,workers):
    decision=read(HERE/'screen_decision.json')
    assert decision['selected']==arm
    ev.verify(decision['hashes']);ev.batch('D3',arm,workers)
if __name__=='__main__':
    op,*args=sys.argv[1:]
    {'freeze':preregister,'decide':decide,'d3':queue_d3}[op](*args)
