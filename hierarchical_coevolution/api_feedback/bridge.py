"""Bounded official GLM requests, no redirects/retries, crash-safe reservations.

No inference request is allowed before a frozen explicitly confirmed budget exists.
Unknown usage on timeout/failure keeps its full reservation; never counted as free.
Input bound uses UTF-8 bytes plus 512 tokens of framing reserve, not a tokenizer API.
Actual provider usage is checked after each response; an overrun stops further calls.
"""
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
import stat
import time
import uuid
import requests

ENDPOINT='https://open.bigmodel.cn/api/paas/v4/chat/completions'
KEY_PATH=Path('/home/ubuntu/yunpan/.secrets/rsistar_glm_api_key')
RESERVATION=3024

class BridgeError(RuntimeError):pass

def canonical(v):return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def digest(v):return hashlib.sha256(canonical(v).encode()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
    with Path(p).open('x') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def atomic(p,v):
    p=Path(p);tmp=p.with_suffix('.tmp');tmp.write_text(canonical(v));os.replace(tmp,p)

def initialize(directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    config={'confirmed':True,'endpoint':ENDPOINT,'model':'glm-5.3','max_requests':3,'max_total_reserved_tokens':10000,'input_token_reserve':2000,'max_tokens':1024,'reasoning_effort':'low','retries':0,'confirmed_date':'2026-11-18','authorization':'User explicitly confirmed official endpoint and these limits in this conversation.'}
    write(directory/'budget.json',config)
    atomic(directory/'ledger.json',{'budget_sha256':digest(config),'requests':[],'halted':False})


def error_details(payload,key,retry_after=None):
    error=payload.get('error',{}) if isinstance(payload,dict) else {}
    if not isinstance(error,dict):error={}
    code=str(error.get('code',''))
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,40}',code):code=None
    message=error.get('message')
    if isinstance(message,str):
        for secret in [key]+[p for p in key.split('.') if len(p)>8]:
            message=message.replace(secret,'[REDACTED]')
        message=re.sub(r'Bearer\s+\S+','Bearer [REDACTED]',message,flags=re.I)
        message=''.join(c for c in message if c.isprintable())[:500]
    else:message=None
    retry_after=str(retry_after) if retry_after is not None else None
    if retry_after is not None and not re.fullmatch(r'[A-Za-z0-9,: +\-]{1,80}',retry_after):retry_after=None
    return {'error_code':code,'error_message':message,'retry_after':retry_after}


def authorize_one_retry(directory,reason):
    """Caller must have fresh user authorization; keeps original budget and history."""
    directory=Path(directory)
    with (directory/'requests.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ledger=read(directory/'ledger.json')
        if not reason or not ledger['halted'] or any(r['status']=='pending' for r in ledger['requests']):raise BridgeError('retry_not_eligible')
        if len(ledger['requests'])>=3 or sum(r['reserved_tokens'] for r in ledger['requests'])+RESERVATION>10000:raise BridgeError('budget_exhausted')
        if ledger.get('retry_authorization',{}).get('remaining_uses',0):raise BridgeError('retry_already_authorized')
        ledger.setdefault('retry_authorization_history',[]).append({'reason':reason,'authorized_unix':time.time(),'after_requests':len(ledger['requests'])})
        ledger['retry_authorization']={'phase':'repair','remaining_uses':1}
        atomic(directory/'ledger.json',ledger)


def post(body,key):
    # requests does not retry by default. Redirects must not forward the credential.
    with requests.Session() as session:
        with session.post(ENDPOINT,json=body,headers={'Authorization':'Bearer '+key},timeout=(15,180),allow_redirects=False,stream=True) as response:
            if response.status_code!=200:
                # Bounded decompressed error body; redact before persisting any text.
                payload={}
                try:
                    raw=b''
                    for chunk in response.iter_content(4096):
                        raw+=chunk
                        if len(raw)>16384:raise ValueError('error_body_too_large')
                    payload=json.loads(raw)
                except Exception:pass
                return response.status_code,error_details(payload,key,response.headers.get('Retry-After'))
            chunks=[];size=0
            for chunk in response.iter_content(8192):
                size+=len(chunk)
                if size>1024*1024:raise BridgeError('response_too_large')
                chunks.append(chunk)
            return 200,json.loads(b''.join(chunks))


def request(directory,phase,messages,validator,transport=None):
    directory=Path(directory);config=read(directory/'budget.json')
    expected=(config.get('confirmed') is True and config.get('endpoint')==ENDPOINT and config.get('model')=='glm-5.3' and config.get('max_requests')==3 and config.get('max_total_reserved_tokens')==10000 and config.get('input_token_reserve')==2000 and config.get('max_tokens')==1024 and config.get('reasoning_effort')=='low' and config.get('retries')==0)
    if not expected:raise BridgeError('budget_not_confirmed_or_changed')
    if phase not in ('initial','feedback','repair'):raise BridgeError('invalid_phase')
    if not isinstance(messages,list) or not messages or any(set(m)!={'role','content'} or m['role'] not in ('system','user') or not isinstance(m['content'],str) for m in messages):raise BridgeError('invalid_messages')
    bound=len(canonical(messages).encode('utf-8'))+512
    if bound>2000:raise BridgeError('input_too_large')
    body={'model':'glm-5.3','messages':messages,'thinking':{'type':'enabled'},'reasoning_effort':'low','max_tokens':1024,'stream':False,'response_format':{'type':'json_object'}}
    identity=digest({'body':body,'phase':phase})
    lock=(directory/'requests.lock').open('a')
    with lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ledger=read(directory/'ledger.json')
        if ledger['budget_sha256']!=digest(config):raise BridgeError('frozen_budget_changed')
        for row in ledger['requests']:
            if row['identity']==identity:
                if row['status']=='complete':
                    result=read(directory/row['directory']/'result.json');validator(result['response']);return result
                raise BridgeError('duplicate_failed_or_pending_request_no_automatic_retry')
        grant=ledger.get('retry_authorization',{})
        authorized_retry=(phase=='repair' and grant.get('phase')=='repair' and grant.get('remaining_uses')==1)
        if ledger['halted'] and not authorized_retry:raise BridgeError('ledger_halted')
        if len(ledger['requests'])>=3 or sum(r['reserved_tokens'] for r in ledger['requests'])+RESERVATION>10000:raise BridgeError('budget_exhausted')
        if transport is None:
            if stat.S_IMODE(KEY_PATH.stat().st_mode)&0o077:raise BridgeError('credential_permissions')
            key=KEY_PATH.read_text().strip()
            if not key:raise BridgeError('empty_credential')
            if key in canonical(messages):raise BridgeError('credential_in_prompt')
        else:key='fake-offline-test-credential'
        num=len(ledger['requests'])+1;name=f'{num:02d}_{phase}';out=directory/name;out.mkdir()
        body['request_id']=uuid.uuid4().hex
        write(out/'request.json',{'body':body,'input_reserve_estimate':bound,'credential_logged':False,'bridge_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
        row={'identity':identity,'directory':name,'phase':phase,'status':'pending','reserved_tokens':RESERVATION,'input_bound_estimate':bound,'started_unix':time.time()}
        if authorized_retry:
            grant['remaining_uses']=0
            ledger['halted']=False
            row['explicit_user_authorized_retry']=True
        ledger['requests'].append(row);atomic(directory/'ledger.json',ledger)
        try:
            status,payload=(transport or post)(body,key)
            row['http_status']=status
            if status!=200:
                if isinstance(payload,dict):
                    row['provider_error_code']=payload.get('error_code')
                    row['provider_error_message']=payload.get('error_message')
                    row['retry_after']=payload.get('retry_after')
                ledger['halted']=True
                raise BridgeError('http_'+str(status))
            usage=payload.get('usage') or {};row['usage']=usage
            for k in ('prompt_tokens','completion_tokens','total_tokens'):
                if type(usage.get(k)) is not int or usage[k]<0:raise BridgeError('missing_or_invalid_usage')
            if usage['total_tokens']!=usage['prompt_tokens']+usage['completion_tokens']:raise BridgeError('inconsistent_usage')
            if usage['prompt_tokens']>2000 or usage['completion_tokens']>1024 or usage['total_tokens']>RESERVATION:
                ledger['halted']=True;raise BridgeError('provider_usage_exceeded_reservation')
            choice=payload['choices'][0];message=choice['message']
            if choice.get('finish_reason')!='stop':raise BridgeError('incomplete_output')
            if message.get('tool_calls'):raise BridgeError('unexpected_tool_calls')
            content=message.get('content')
            if not isinstance(content,str) or not content:raise BridgeError('empty_output')
            if key in content:raise BridgeError('credential_in_response')
            parsed=json.loads(content);validator(parsed)
            result={'response':parsed,'usage':usage,'request_id':body['request_id'],'provider_model':payload.get('model'),'provider_id':payload.get('id'),'reasoning_saved':False,'model_parameters_updated':False}
            write(out/'result.json',result);row['status']='complete';return result
        except BaseException as e:
            # No provider exception text, headers, or raw response is logged.
            safe=str(e) if type(e) is BridgeError else type(e).__name__
            row.update(status='failed',error=safe)
            raise BridgeError(safe) from None
        finally:
            row['finished_unix']=time.time();atomic(directory/'ledger.json',ledger)
