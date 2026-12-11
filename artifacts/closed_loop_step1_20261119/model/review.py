import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
def read(p):
    return json.loads(Path(p).read_text())
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def model_response(folder):
    client=read(folder/'client.json')
    assert not client['is_error'] and client['num_turns']==1
    answer=client['result'].strip()
    if answer.startswith('```'):
        answer=answer[answer.index('\n')+1:answer.rindex('```')]
    return json.loads(answer), {k:client['usage'].get(k,0) for k in ('input_tokens','output_tokens','cache_read_input_tokens','cache_creation_input_tokens')}
def write(path,d):
    if path.exists(): raise FileExistsError(path)
    tmp=path.with_suffix('.pending')
    tmp.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n')
    tmp.rename(path)
def improve():
    folder=HERE/'improve'
    answer,usage=model_response(folder)
    true={'D2.19':(2,1,'win'),'D3.21':(2,3,'loss')}
    w=answer['witness']
    assert (w['chosen'],w['observed_exposure_after'],w['outcome'])==true[w['id']]
    weight=answer['route_weight']
    assert weight in (.025,.05,.1,.2)
    record=dict(status='frozen',base_sha256='7a3639126ee039ad1519b975e1cc155b3f084509189b84fa561e984af1f49a18',route_weight=weight,
                witness_verified=True,model_response=answer,usage=usage,
                prompt_sha256=sha(folder/'prompt.txt'),response_sha256=sha(folder/'client.json'))
    write(HERE/'contract.json',record)
    print(json.dumps(record,ensure_ascii=False))
if __name__=='__main__':improve()
