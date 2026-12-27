"""Materialize a proposed contrastive planning instruction without any model call.
No new or held-out outcomes are read. Both conditions have identical instructions.
"""
from pathlib import Path
import json,hashlib
here=Path(__file__).resolve().parent
root=here.parents[1]/'runs/bicoskill_p9/smac'
def h(t):return hashlib.sha256(t.encode()).hexdigest()
def build(seed,node):
    assert node in ('joint2','open2') and seed in range(31101,31119)
    old=(root/str(seed)/'calls'/node/'try_0/prompt.txt').read_text()
    preset,data=old.rstrip().rsplit('\n',1)
    pkt=json.loads(data)
    measured=int(node=='joint2')
    assert pkt['round_to_design']==2 and pkt['latest_measured_round']==measured
    assert len(pkt['feedback'])==measured+1
    body=preset+'\n'+(here/'exploration.txt').read_text().strip()+'\n'+data
    assert json.loads(body.splitlines()[-1])==pkt and len(body)<55000
    return old,body,pkt
def main():
    digests={}
    for seed in range(31101,31119):
        samples=[]
        for node in ['joint2','open2']:
            old,body,pkt=build(seed,node)
            samples.append(pkt)
            digests[f'{seed}/{node}']={'source':h(old),'proposed':h(body),'characters':len(body)}
            if seed==31101:(here/f'{node}.example.txt').write_text(body)
        assert samples[0]['library']==samples[1]['library']
        assert samples[0]['standing_tactics']==samples[1]['standing_tactics']
    (here/'prompt_check.json').write_text(json.dumps(digests,indent=2)+'\n')
    print(len(digests),'archived prompts checked, new requests=0')
if __name__=='__main__':main()
