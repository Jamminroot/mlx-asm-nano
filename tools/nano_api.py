"""NemoChonk v15 template and HTTP adapters for the mlx-asm Metal worker."""
import base64
import codecs
import json
import math
from pathlib import Path
import re
import secrets
import select
import signal
import time

from jinja2 import Environment, TemplateError


def invalid(message):
    raise ValueError(message)


def template():
    # Only markup emitted by the pinned GGUF template is a control token.
    # A literal [/INST] in a user message must remain ordinary text.
    text = Path(__file__).with_name('nano.jinja').read_text()
    for start, name in [(3,'INST'), (5,'AVAILABLE_TOOLS'), (7,'TOOL_RESULTS'),
                        (17,'SYSTEM_PROMPT'), (34,'THINK'), (36,'MODEL_SETTINGS')]:
        text = text.replace(f'[{name}]', chr(0xe000+start))
        text = text.replace(f'[/{name}]', chr(0xe001+start))
    text = text.replace('[TOOL_CALLS]', chr(0xe009)).replace('[ARGS]', chr(0xe020))
    env = Environment()
    env.filters['tojson'] = lambda obj: json.dumps(obj, ensure_ascii=False)
    return env.from_string(text)


TEMPLATE = template()
CONTROL = re.compile('([\ue000-\ue025])')


def request(body):
    messages = body.get('messages')
    if not isinstance(messages,list) or not messages or not all(isinstance(m,dict) for m in messages):
        invalid('Expected messages')
    for m in messages:
        if m.get('role') == 'developer':
            m['role'] = 'system'
        if isinstance(m.get('content'),list) and any(
                not isinstance(c,dict) or c.get('type') not in ('text','thinking') for c in m['content']):
            invalid('NemoChonk supports text only')
    if CONTROL.search(json.dumps(body,ensure_ascii=False)):
        invalid('Reserved template character')
    prompt = TEMPLATE.render(messages=messages, tools=body.get('tools') if body.get('tool_choice')!='none' else [],
                             bos_token='', eos_token=chr(0xe002), raise_exception=invalid,
                             reasoning_effort=body.get('reasoning_effort','high'),
                             response_format=body.get('response_format'))
    parts = [ord(s)-0xe000 if CONTROL.fullmatch(s) else s for s in CONTROL.split(prompt) if s]
    limit = body.get('max_completion_tokens',body.get('max_tokens',65536))
    if not isinstance(limit,int) or limit<1:
        invalid('Invalid max_tokens')
    opts = dict(parts=parts,limit=min(limit,65536),seed=int(body.get('seed',secrets.randbits(63)))%(1<<63))
    for k, default, cap in [('temperature',1,10),('min_p',.005,1),('top_p',1,1),('top_k',0,262144),
                            ('repeat_penalty',1,100),('repeat_last_n',64,65536)]:
        v = body.get(k,default)
        if not isinstance(v,(float,int)) or not math.isfinite(v) or not 0<=v<=cap:
            invalid('Invalid '+k)
        if k in ('top_k','repeat_last_n') and not isinstance(v,int):
            invalid('Expected integer '+k)
        opts[k]=v
    return opts


def anthropic(body):
    messages=[]
    if body.get('system'):
        messages.append(dict(role='system',content=body['system']))
    for m in body['messages']:
        if isinstance(m['content'],str):
            messages.append(m)
            continue
        msg=dict(role=m['role'],content='')
        for part in m['content']:
            kind=part['type']
            if kind=='tool_result':
                messages.append(dict(role='tool',tool_call_id=part['tool_use_id'],content=part['content']))
            elif kind=='tool_use':
                msg.setdefault('tool_calls',[]).append(dict(id=part['id'],type='function',
                    function=dict(name=part['name'],arguments=part['input'])))
            elif kind=='text':
                msg['content']+=part['text']
            elif kind=='thinking':
                msg['reasoning_content']=part['thinking']
            else:
                invalid('Unsupported content block')
        if msg['content'] or msg.get('tool_calls'):
            messages.append(msg)
    tools=[dict(type='function',function=dict(name=t['name'],description=t.get('description',''),
                parameters=t['input_schema'])) for t in body.get('tools',[])]
    return dict(body,messages=messages,tools=tools,stop=body.get('stop_sequences'))


class Output:
    def __init__(self,handler,body,claude,meta):
        self.handler=handler
        self.stream=body.get('stream',False)
        self.claude=claude
        self.meta=meta
        self.base=dict(id='chatcmpl-'+secrets.token_hex(10),created=int(time.time()),model=body['model'])
        self.msg=dict(role='assistant',content='')
        self.blocks=[]
        self.open_kind=None
        if self.stream:
            handler.send_response(200)
            handler.send_header('Content-Type','text/event-stream')
            handler.send_header('Cache-Control','no-store')
            handler.end_headers()
            if claude:
                self.event('message_start',message=self.message(None,0))
            else:
                self.delta(role='assistant')

    def event(self,kind=None,**obj):
        prefix=''
        if kind:
            obj['type']=kind
            prefix=f'event: {kind}\n'
        self.handler.wfile.write((prefix+'data: '+json.dumps(obj,ensure_ascii=False)+'\n\n').encode())

    def delta(self,finish=None,**fields):
        self.event(**self.base,object='chat.completion.chunk',
                   choices=[dict(index=0,delta=fields,finish_reason=finish)])

    def message(self,reason,n):
        return dict(id=self.base['id'],model=self.base['model'],role='assistant',type='message',
                    content=self.blocks,stop_reason=reason,stop_sequence=None,
                    usage=dict(input_tokens=self.meta['prompt'],output_tokens=n))

    def close_block(self):
        if self.open_kind and self.stream:
            self.event('content_block_stop',index=len(self.blocks)-1)
        self.open_kind=None

    def text(self,field,piece):
        if not piece:return
        self.msg[field]=self.msg.get(field,'')+piece
        if not self.claude:
            if self.stream:self.delta(**{field:piece})
            return
        kind='text' if field=='content' else 'thinking'
        if self.open_kind!=kind:
            self.close_block()
            self.open_kind=kind
            self.blocks.append(dict(type=kind,**{kind:''}))
            if self.stream:self.event('content_block_start',index=len(self.blocks)-1,content_block=self.blocks[-1])
        self.blocks[-1][kind]+=piece
        if self.stream:self.event('content_block_delta',index=len(self.blocks)-1,
                                  delta=dict(type=kind+'_delta',**{kind:piece}))

    def tool(self,name,args):
        try:
            obj=json.loads(args)
        except ValueError:
            self.text('content','[TOOL_CALLS]'+name+'[ARGS]'+args)
            return
        calls=self.msg.setdefault('tool_calls',[])
        call=dict(id=secrets.token_hex(5)[:9],type='function',function=dict(name=name,arguments=args))
        if self.claude:
            self.close_block()
            index=len(self.blocks)
            block=dict(type='tool_use',name=name,id=call['id'],input={})
            if self.stream:
                self.event('content_block_start',index=index,content_block=block)
                self.event('content_block_delta',index=index,delta=dict(type='input_json_delta',partial_json=args))
                self.event('content_block_stop',index=index)
            self.blocks.append(dict(block,input=obj))
        elif self.stream:
            self.delta(tool_calls=[dict(call,index=len(calls))])
        calls.append(call)

    def finish(self,reason,n,timings):
        if self.msg.get('tool_calls') and reason!='length':reason='tool_calls'
        if self.claude:
            self.close_block()
            stop={'length':'max_tokens','tool_calls':'tool_use','stop':'end_turn'}[reason]
            if not self.stream:return self.handler.reply(200,self.message(stop,n))
            self.event('message_delta',delta=dict(stop_reason=stop,stop_sequence=None),usage=dict(output_tokens=n))
            self.event('message_stop')
            return
        count=self.meta['prompt']
        usage=dict(prompt_tokens=count,completion_tokens=n,total_tokens=count+n,
                   prompt_tokens_details=dict(cached_tokens=self.meta['cached']))
        if self.stream:
            self.event(**self.base,object='chat.completion.chunk',usage=usage,timings=timings,
                       choices=[dict(index=0,delta={},finish_reason=reason)])
            self.handler.wfile.write(b'data: [DONE]\n\n')
        else:
            self.handler.reply(200,dict(**self.base,object='chat.completion',usage=usage,timings=timings,
                choices=[dict(index=0,message=self.msg,finish_reason=reason)]))


def serve(handler,child,body,claude):
    try:
        if claude:body=anthropic(body)
        req=request(body)
        if body.get('n',1)!=1:
            invalid('Single-sequence backend requires n=1')
        stops=body.get('stop') or []
        if isinstance(stops,str):stops=[stops]
        if not isinstance(stops,list) or not all(isinstance(s,str) and s for s in stops):
            invalid('Invalid stop sequences')
        wire=json.dumps(req,ensure_ascii=False).encode()+b'\n'
    except (TemplateError,KeyError,TypeError,AttributeError,ValueError,OverflowError) as exc:
        return handler.error(400,str(exc))
    begin=time.monotonic()
    child.stdin.write(wire)
    child.stdin.flush()
    buffer=bytearray()
    def read():
        while b'\n' not in buffer:
            chunk=child.stdout.read1(8192)
            if not chunk:raise RuntimeError('Nano Metal worker exited')
            buffer.extend(chunk)
        line,_,rest=buffer.partition(b'\n')
        buffer[:]=rest
        return json.loads(line)
    meta=read()
    if 'error' in meta:return handler.error(400,meta['error'])
    done=False
    try:
        out=Output(handler,body,claude,meta)
        decoder=codecs.getincrementaldecoder('utf-8')('replace')
        field='content'
        n=0
        first=None
        name=args=pending=''
        stopped=False
        while True:
            # Long prefills can outlive the client. Wait on the socket as well
            # as the worker so a cancelled request releases the model lock.
            if not buffer:
                ready=select.select([child.stdout,handler.connection],[],[],1200)[0]
                if not ready or handler.connection in ready:
                    return
            e=read()
            if 'done' in e:
                done=True
                break
            if stopped:continue
            n+=1
            first=first or time.monotonic()
            token=e['id']
            if token in (34,35,9,32):
                if token==9 and field=='args':
                    out.tool(name,args)
                if pending:out.text(field,pending)
                pending=''
                field={34:'reasoning_content',35:'content',9:'name',32:'args'}[token]
                if token==9:name=args=''
                continue
            text=decoder.decode(base64.b64decode(e['bytes']))
            if field=='name':name+=text
            elif field=='args':args+=text
            elif stops and field=='content':
                pending+=text
                pos=min((pending.index(s) for s in stops if s in pending),default=-1)
                if pos>=0:
                    out.text(field,pending[:pos])
                    pending=''
                    stopped=True
                    child.send_signal(signal.SIGUSR1)
                else:
                    keep=max(map(len,stops))-1
                    if len(pending)>keep:
                        out.text(field,pending[:len(pending)-keep])
                        pending=pending[len(pending)-keep:]
            else:out.text(field,text)
        if pending:out.text(field,pending)
        if field=='args' and e['done']!='length':out.tool(name,args)
        end=time.monotonic()
        first=first or end
        out.finish(e['done'],n,dict(prompt_per_second=(meta['prompt']-meta['cached'])/max(first-begin,.0001),
                   predicted_per_second=max(n-1,0)/max(end-first,.0001),cache_n=meta['cached']))
    finally:
        if not done and child.poll() is None:
            child.send_signal(signal.SIGUSR1)
            while 'done' not in read():pass
