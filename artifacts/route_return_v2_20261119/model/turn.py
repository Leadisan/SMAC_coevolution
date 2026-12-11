from pathlib import Path
import os,sys,json,subprocess,tempfile,threading,hashlib
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
p=Path(__file__).resolve().parent
node='/home/ubuntu/.vscode-server/cli/servers/Stable-e646868227c3e3a9e3f24277c8c7220be42c0be7/server/node'
cli='/home/ubuntu/yunpan/.cache/rsistar-claude/cc2130/cli.js'
purpose,mode=sys.argv[1:];assert purpose in ('improve','verify','confirm') and mode in ('offline','live')
work=p/purpose;work.mkdir(exist_ok=True); prompt=(work/'prompt.txt').read_text()
class H(BaseHTTPRequestHandler):
 def log_message(self,*a):pass
 def do_POST(self):
  self.server.seen+=1
  d=json.loads(self.rfile.read(int(self.headers['content-length'])))
  msg=dict(id='msg_abc',role='assistant',model='glm-5.3',type='message',content=[{'type':'text','text':'{}'}],stop_reason='end_turn',stop_sequence=None,usage={'input_tokens':1,'output_tokens':1})
  if d.get('stream'):
   xs=[('message_start',{'type':'message_start','message':dict(msg,content=[],stop_reason=None)}),('content_block_start',dict(index=0,content_block={'type':'text','text':''})),('content_block_delta',dict(index=0,delta={'type':'text_delta','text':'{}'})),('content_block_stop',dict(index=0)),('message_delta',dict(delta={'stop_reason':'end_turn','stop_sequence':None},usage={'output_tokens':1})),('message_stop',{})]
   resp=''.join('event: '+k+'\ndata: '+json.dumps(dict(v,type=k))+'\n\n' for k,v in xs).encode()
  else:resp=json.dumps(msg).encode()
  self.send_response(200);self.send_header('Content-Type','text/event-stream' if d.get('stream') else 'application/json');self.send_header('Content-Length',str(len(resp)));self.end_headers();self.wfile.write(resp)
if mode=='offline':
 srv=ThreadingHTTPServer(('127.0.0.1',0),H);srv.seen=0;threading.Thread(target=srv.serve_forever,daemon=True).start()
 base='http://127.0.0.1:'+str(srv.server_port);key='dummy';(work/'offline.receipt').unlink(missing_ok=True)
else:
 assert json.loads((work/'offline.check').read_text())['prompt_sha256']==hashlib.sha256(prompt.encode()).hexdigest()
 (work/'live.lock').touch(exist_ok=False)
 base='https://open.bigmodel.cn/api/anthropic';key=Path('/home/ubuntu/yunpan/.secrets/rsistar_glm_api_key').read_text().strip()
with tempfile.TemporaryDirectory(dir=p) as w:
 env=dict(PATH='/usr/bin:/bin',HOME=w,CLAUDE_CONFIG_DIR=w,ANTHROPIC_BASE_URL=base,ANTHROPIC_API_KEY=key,CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC='1',DISABLE_AUTOUPDATER='1',CLAUDE_CODE_MAX_RETRIES='0',CLAUDE_CODE_EFFORT_LEVEL='low',CLAUDE_CODE_EXTRA_BODY='{"reasoning_effort":"low","output_config":{"effort":"low"}}',CLAUDE_CODE_MAX_OUTPUT_TOKENS={'improve':'1200','verify':'768','confirm':'320'}[purpose],MAX_THINKING_TOKENS='0',CALL_RECEIPT=str(work/(mode+'.receipt')))
 c=[node,'-r',str(p/'limit.cjs'),cli,'-p','--model','glm-5.3','--tools','','--strict-mcp-config','--no-session-persistence','--setting-sources','','--system-prompt','Review StarCraft II game controller evidence. JSON only.','--output-format','json','--max-turns','1']
 res=subprocess.run(c,cwd=w,env=env,input=prompt,capture_output=True,text=True,timeout=90)
 if mode=='offline':
  print('POST count',srv.seen,'guard', (work/'offline.receipt').exists(),'exit',res.returncode,'msg',res.stdout[-550:],res.stderr[:250]);assert res.returncode==0 and srv.seen==1 and (work/'offline.receipt').is_file() and json.loads(res.stdout)['result']=='{}'
  (work/'offline.check').write_text(json.dumps(dict(prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),observed_requests=srv.seen)))
 else:
  (work/'client.json').write_text(res.stdout.replace(key,'[redacted]'));(work/'stderr.txt').write_text(res.stderr.replace(key,'[redacted]'));print('client exit',res.returncode);assert (work/'live.receipt').exists()
