"""Supervise the authorized first-round screen; fail closed on incomplete prerequisites."""
import datetime,hashlib,json,os,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path('/home/ubuntu/yunpan/RSI-STAR');SIM=ROOT/'SMAC_skills/sc2_skill_adapter/.venv/bin/python';TRAIN=ROOT/'.venv-coevolution/bin/python'
JOB=ROOT/'artifacts/coevolution_v2_inputs_20261117';SMOKE=ROOT/'artifacts/coevolution_v2_smoke_20261117';SCREEN=ROOT/'artifacts/coevolution_v2_screen_20261117';MODEL=Path('/home/ubuntu/yunpan/models/Qwen3-8B');UPPER=ROOT/'artifacts/coevolution_v2_upper_20261117'
ENV=dict(os.environ,PYTHONNOUSERSITE='1',HF_HOME='/home/ubuntu/yunpan/.cache/huggingface',TOKENIZERS_PARALLELISM='false',CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',TMPDIR='/home/ubuntu/yunpan/RSI-STAR/artifacts/coevolution_v2_inputs_20261117/tmp')
Path(ENV['TMPDIR']).mkdir(exist_ok=True)
def status(stage,**extra):
    obj={'stage':stage,'pid':os.getpid(),'updated_at':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),**extra}
    tmp=JOB/'pipeline_status.tmp';tmp.write_text(json.dumps(obj,indent=2));tmp.replace(JOB/'pipeline_status.json');print(json.dumps(obj),flush=True)
def run(cmd,log):
    with log.open('x') as f:
        child=subprocess.Popen(list(map(str,cmd)),cwd=ROOT,env=ENV,stdout=f,stderr=subprocess.STDOUT)
        status('running',command=list(map(str,cmd)),child_pid=child.pid,log=str(log))
        code=child.wait()
    if code:raise RuntimeError(f'Command exit {code}: {cmd}; log={log}')
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def main():
    status('waiting_smoke_completion')
    deadline=time.monotonic()+12*3600
    while not (SMOKE/'result.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('Smoke did not complete within 12h')
        if 'Traceback (most recent call last)' in (SMOKE/'run.log').read_text():raise RuntimeError('Smoke failed, see run.log')
        time.sleep(30)
    if not (SMOKE/'independent_audit.json').exists():run([TRAIN,'experiment_tools/audit_coevolution_v2.py',SMOKE],JOB/'smoke_audit.log')
    assert json.loads((SMOKE/'independent_audit.json').read_text())['status']=='passed'
    if not (SMOKE/'boundary_trees.json').exists():run([TRAIN,'-m','hierarchical_coevolution.coevolution_v2.trees','--study',SMOKE],JOB/'smoke_trees.log')
    status('waiting_model_download',model=str(MODEL),smoke_audit='passed')
    source=json.loads((MODEL/'source.json').read_text());weights=[s for s in source['files'] if s['name'].endswith('.safetensors')]
    deadline=time.monotonic()+24*3600
    while not all((MODEL/'model'/s['name']).is_file() and (MODEL/'model'/s['name']).stat().st_size==s['size'] for s in weights):
        if time.monotonic()>deadline:raise TimeoutError('Model download did not complete within 24h')
        if 'Traceback (most recent call last)' in (MODEL/'download.log').read_text():raise RuntimeError('Model download failed; do not load partial weights')
        time.sleep(30)
    status('verifying_model_sha256')
    checked=[]
    for s in weights:
        got=digest(MODEL/'model'/s['name']);assert got==s['lfs']['sha256'],f"Weight checksum mismatch: {s['name']}";checked.append({'name':s['name'],'sha256':got,'bytes':s['size']})
    index=json.loads((MODEL/'model/model.safetensors.index.json').read_text());assert set(index['weight_map'].values())=={s['name'] for s in weights}
    verification={'status':'verified','repo':source['repo'],'revision':source['revision'],'files':checked}
    (MODEL/'verified.json').write_text(json.dumps(verification,indent=2))
    run([TRAIN,'-u','-m','hierarchical_coevolution.coevolution_v2.upper','--model',MODEL/'model','--out',UPPER],JOB/'upper.log')
    run([SIM,'-m','hierarchical_coevolution.coevolution_v2.study','prepare','--study',SCREEN,'--kind','screen'],JOB/'screen_prepare.log')
    run([SIM,'-u','-m','hierarchical_coevolution.coevolution_v2.study','run','--study',SCREEN,'--candidates',UPPER/'candidates.json'],JOB/'screen_run.log')
    run([TRAIN,'experiment_tools/audit_coevolution_v2.py',SCREEN],JOB/'screen_audit.log')
    run([TRAIN,'-m','hierarchical_coevolution.coevolution_v2.trees','--study',SCREEN],JOB/'screen_trees.log')
    status('first_round_screen_complete',result=str(SCREEN/'result.json'),automatic_promotion=False,llm_parameters_updated=False,four_round_study_complete=False)
if __name__=='__main__':
    try:main()
    except BaseException as e:status('failed',error=repr(e));traceback.print_exc();sys.exit(1)
