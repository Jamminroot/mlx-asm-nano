"""Single-resident front end for mlx-asm Qwen4 and NemoChonk on Apple Silicon."""
import contextlib
import hmac
import http.client
import json
import os
from pathlib import Path
import secrets
import select
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

QWEN = 'qwen4-35b-a3b'
NANO = 'nemochonk-nano-95b-a7b'
CONTEXT = {QWEN: 524288, NANO: 65536}
ALIASES = {QWEN: QWEN, 'mlx-asm-qwen4': QWEN, 'refit': QWEN,
           NANO: NANO, 'mistral-5-nano': NANO, NANO+'-preview': NANO,
           'mistralai/'+NANO+'-preview': NANO, 'mlx-asm-nemochonk': NANO}
HERE = Path(__file__).resolve().parent
HOME = Path.home()
ROOT = Path(os.getenv('MLXASM_ROOT', HOME/'DEV/mlx-asm'))
HOST = '127.0.0.1'
PORT = 18097
MAX_BODY = 16*1024*1024


def resolve(name):
    if name is None:
        return QWEN
    if not isinstance(name,str):
        return None
    return ALIASES.get(name.lower().removesuffix('@book2'))


def prepare(model, body, path):
    if path == '/v1/messages':
        return body
    body['model'] = model
    effort = body.get('reasoning_effort')
    if model == NANO:
        body.pop('enable_thinking',None)
        if effort in ('xhigh','max'):
            body['reasoning_effort']='max'
        elif effort in ('off','none'):
            body['reasoning_effort']='low'
        elif effort == 'medium':
            body['reasoning_effort']='high'
        for key,value in dict(temperature=1.,top_p=1.,top_k=0,min_p=.005,
                              repeat_penalty=1.,parallel_tool_calls=True).items():
            body.setdefault(key,value)
    else:
        if effort=='max':
            body['reasoning_effort']='xhigh'
        if body.get('enable_thinking', True) and effort not in ('off','none'):
            if 'chat_template_kwargs' not in body:
                body.setdefault('reasoning_effort','high')
            for key,value in dict(temperature=1.,top_p=.95,top_k=20,min_p=0.).items():
                body.setdefault(key,value)
    return body


def safe():
    def read(*args):
        return subprocess.check_output(args,text=True,timeout=5)
    if (read('/usr/sbin/sysctl','-n','kern.memorystatus_vm_pressure_level').strip()!='1' or
        'No thermal warning' not in read('/usr/bin/pmset','-g','therm')):
        raise RuntimeError('Check AC power, memory pressure, swap and temperature before loading')
    for line in read('/bin/ps','-axo','rss,comm').splitlines()[1:]:
        rss,exe=line.split(None,1)
        if int(rss)>8*1024**2 or exe.split('/')[-1] in ('mlx-asm','mlx-asm-nano','llama-server'):
            raise RuntimeError('Another large process is active')


class Engine:
    def __init__(self, qwen):
        self.qwen=qwen
        self.lock=threading.Lock()
        self.child=None
        self.active=None
        self.loading=None
        self.secret=secrets.token_hex(24)
        self.closing=False

    def running(self):
        return self.child is not None and self.child.poll() is None

    def stop(self):
        self.active=None
        if self.running():
            self.child.terminate()
            try:
                self.child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.child.kill()
                self.child.wait(timeout=10)
        if self.child:
            for pipe in (self.child.stdin,self.child.stdout):
                if pipe:pipe.close()
        self.child=None

    def command(self, model):
        if model==QWEN:
            cmd=self.qwen.copy()
            cmd[cmd.index('--host')+1]=HOST
            cmd[cmd.index('--port')+1]=str(PORT)
            return cmd
        shards=sorted((HOME/'models/nemochonk-nano/unsloth-230bd63').glob('*.gguf'))
        if [s.stat().st_size for s in shards]!=[49963182176,8061577568]:
            raise RuntimeError('Incomplete NemoChonk UD-Q8_K_XL')
        import nano_api
        self.nano=nano_api
        return [str(ROOT/'build'/'mlx-asm-nano'),*map(str,shards)]

    def select(self,model):
        if self.closing:
            raise RuntimeError('Shutting down')
        if self.active==model and self.running():
            return
        cmd=self.command(model)
        if not os.access(cmd[0],os.X_OK) or not os.path.isfile(cmd[1] if model==QWEN else cmd[2]):
            raise RuntimeError('Missing backend or weights: '+model)
        previous=self.active if self.running() else None
        try:
            self.start(model,cmd)
        except Exception:
            if previous and not self.closing:
                self.start(previous,self.command(previous))
            raise

    def start(self,model,cmd):
        self.loading=model
        try:
            self.stop()
            safe()
            if model==NANO:
                self.child=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
                if not select.select([self.child.stdout],[],[],180)[0] or \
                        self.child.stdout.readline().strip()!=b'{"ready":true}':
                    raise RuntimeError('mlx-asm Nano failed to initialize')
                self.active=model
                print('Ready',model,'mlx-asm Metal',flush=True)
                return
            with socket.socket() as sock:
                sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
                sock.bind((HOST,PORT))
            print('Loading',model,flush=True)
            self.child=subprocess.Popen(cmd,env=dict(os.environ,MLXASM_API_KEY=self.secret),
                                        stdin=subprocess.DEVNULL)
            deadline=time.monotonic()+180
            while self.running() and not self.closing and time.monotonic()<deadline:
                try:
                    with contextlib.closing(http.client.HTTPConnection(HOST,PORT,timeout=2)) as conn:
                        conn.request('GET','/v1/models',headers={'Authorization':'Bearer '+self.secret})
                        resp=conn.getresponse()
                        if resp.status==200 and model in [x['id'] for x in json.load(resp)['data']]:
                            self.active=model
                            print('Ready',model,flush=True)
                            return
                except (OSError,http.client.HTTPException):
                    pass
                time.sleep(.25)
            raise RuntimeError('Backend failed to start: '+model)
        except Exception:
            self.stop()
            raise
        finally:
            self.loading=None


class Handler(BaseHTTPRequestHandler):
    timeout=30
    # HTTP/1.0 close framing also works for SSE; never buffer a whole generation.
    def log_message(self,*args):
        pass

    def reply(self,status,obj,mime='application/json'):
        data=obj if isinstance(obj,bytes) else json.dumps(obj).encode()
        self.send_response(status)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        self.wfile.write(data)

    def error(self,status,message):
        self.reply(status,{'error':{'message':message}})

    def auth(self):
        key=self.server.key
        if any(hmac.compare_digest(self.headers.get(name,'').encode(),value)
               for name,value in [('Authorization',b'Bearer '+key),('x-api-key',key)]):
            return True
        self.error(401,'Invalid API key')
        return False

    def do_GET(self):
        path=self.path.split('?')[0].rstrip('/')
        e=self.server.engine
        active=e.active if e.running() else None
        if path in ('','/index.html'):
            self.reply(200,self.server.ui,'text/html; charset=utf-8')
        elif path=='/health':
            self.reply(200,dict(status='ok',model=active,loading=e.loading,
                                engine='mlx-asm' if active else 'idle',
                                max_ctx=CONTEXT.get(active,0),tools=True,vision=False))
        elif self.auth():
            if path=='/v1/models':
                self.reply(200,dict(object='list',data=[
                    dict(id=m,object='model',owned_by='local',loaded=active==m,meta=dict(n_ctx=n))
                    for m,n in CONTEXT.items()]))
            else:
                self.error(404,'Unknown endpoint')

    def do_POST(self):
        if not self.auth():return
        path=self.path.split('?')[0].rstrip('/')
        if path not in ('/v1/messages','/chat/completions','/v1/chat/completions','/v1/models/load'):
            return self.error(404,'Unknown endpoint')
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<=MAX_BODY:return self.error(413,'Invalid body size')
            body=json.loads(self.rfile.read(n))
            if not isinstance(body,dict):raise ValueError()
        except (ValueError,RecursionError):
            return self.error(400,'Invalid JSON')
        model=resolve(body.get('model'))
        if not model:return self.error(404,'Unknown model; see /v1/models')
        e=self.server.engine
        with e.lock:
            if self.cancelled():return
            try:
                e.select(model)
                if path=='/v1/models/load':
                    return self.reply(200,dict(model=model,loaded=True))
                if self.cancelled():return
                if model==NANO:
                    return e.nano.serve(self,e.child,prepare(model,body,path),path=='/v1/messages')
                with contextlib.closing(http.client.HTTPConnection(HOST,PORT,timeout=1200)) as conn:
                    payload=json.dumps(prepare(model,body,path),ensure_ascii=False,separators=(',',':')).encode()
                    headers={'Authorization':'Bearer '+e.secret,'Content-Type':'application/json'}
                    if 'anthropic-version' in self.headers:headers['anthropic-version']=self.headers['anthropic-version']
                    conn.request('POST','/v1/chat/completions' if path=='/chat/completions' else path,payload,headers)
                    resp=conn.getresponse()
                    self.send_response(resp.status)
                    self.send_header('Content-Type',resp.getheader('Content-Type','application/json'))
                    self.send_header('Cache-Control','no-store')
                    self.end_headers()
                    try:
                        while chunk:=resp.read1(65536):
                            self.wfile.write(chunk)
                    except (OSError,http.client.HTTPException):
                        self.close_connection=True
            except (BrokenPipeError,ConnectionResetError):
                return
            except RuntimeError as exc:
                self.error(503,str(exc))
            except (OSError,subprocess.SubprocessError,http.client.HTTPException):
                self.error(502,'Backend unavailable')

    def cancelled(self):
        return bool(select.select([self.connection],[],[],0)[0] and
                    not self.connection.recv(1,socket.MSG_PEEK))


def main():
    key=os.environ.pop('MLXASM_API_KEY').encode()
    if not key:raise RuntimeError('Missing server key')
    args=sys.argv[1:]
    engine=Engine(args)
    with ThreadingHTTPServer((args[args.index('--host')+1],int(args[args.index('--port')+1])),Handler) as srv:
        srv.key=key
        srv.engine=engine
        srv.ui=(HERE/'studio.html').read_bytes()
        def shutdown(*_):
            engine.closing=True
            threading.Thread(target=srv.shutdown,daemon=True).start()
        signal.signal(signal.SIGTERM,shutdown)
        try:
            srv.serve_forever(.2)
        finally:
            engine.closing=True
            engine.stop()


if __name__=='__main__':main()
