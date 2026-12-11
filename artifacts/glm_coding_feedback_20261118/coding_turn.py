"""One user-requested Claude Code turn. Local preflight uses a dummy credential."""
import os,sys,json,subprocess,tempfile,time,threading,re
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
p=Path(__file__).resolve().parent
exe='/home/ubuntu/yunpan/.cache/rsistar-claude/claude'
live=sys.argv[1:] == ['live']
assert live or sys.argv[1:]==['offline']
requests_seen=[]
class Handler(BaseHTTPRequestHandler):
 def log_message(self,*a): pass
 def do_POST(self):
  dat=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
  requests_seen.append(dict(path=self.path,model=dat.get('model'),max_tokens=dat.get('max_tokens'),bytes=len(json.dumps([dat.get(x) for x in ('system','messages','tools')],ensure_ascii=False).encode()),thinking=dat.get('thinking')))
  self.send_response(429);self.send_header('Content-type','application/json');self.end_headers();self.wfile.write(b'{"type":"error","error":{"type":"rate_limit_error","message":"offline preflight"}}')
if not live:
 srv=ThreadingHTTPServer(('127.0.0.1',0),Handler);threading.Thread(target=srv.serve_forever,daemon=True).start()
else:
 pre=json.loads((p/'offline.json').read_text())
 assert len(pre)==1 and pre[0]['model']=='glm-5.3' and pre[0]['bytes']+300<=2000 and pre[0]['max_tokens']<=1024
base='https://open.bigmodel.cn/api/anthropic' if live else 'http://127.0.0.1:'+str(srv.server_port)
with tempfile.TemporaryDirectory(dir=p) as wd:
 env=dict(PATH='/usr/bin:/bin',HOME=wd,CLAUDE_CONFIG_DIR=wd,ANTHROPIC_BASE_URL=base,ANTHROPIC_API_KEY=Path('/home/ubuntu/yunpan/.secrets/rsistar_glm_api_key').read_text().strip() if live else 'dummy',CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC='1',DISABLE_AUTOUPDATER='1',CLAUDE_CODE_MAX_RETRIES='0',CLAUDE_CODE_MAX_OUTPUT_TOKENS='1024',MAX_THINKING_TOKENS='0',CLAUDE_CODE_SIMPLE='1')
 cmd=[exe,'-p','--bare','--model','glm-5.3','--tools','','--strict-mcp-config','--no-chrome','--no-session-persistence','--setting-sources','','--system-prompt','Review the supplied game config. Return compact JSON only.','--output-format','json','--max-turns','1']
 if live:(p/'live_attempt.lock').touch(exist_ok=False)
 run=subprocess.run(cmd,cwd=wd,env=env,input=(p/'prompt.txt').read_text(),text=True,capture_output=True,timeout=100)
 if live:
  data=(run.stdout+'\n'+run.stderr).replace(env['ANTHROPIC_API_KEY'],'[redacted]')
  (p/'client_result.txt').write_text(data)
  print('exit',run.returncode,'output bytes',len(data))
 else:
  print(run.returncode,requests_seen,run.stderr[:300],run.stdout[:400]);(p/'offline.json').write_text(json.dumps(requests_seen,indent=2))
