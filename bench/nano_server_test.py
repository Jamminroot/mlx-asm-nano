"""CPU-only Rust frontend integration with two isolated fake children.

Run after cargo build in tools/nano-server, with private port 18097 free.
No real weights, launchd changes or production credentials required.
"""
import struct
import http.client
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time
from http.server import BaseHTTPRequestHandler
from socketserver import TCPServer

NANO = "nemochonk-nano-95b-a7b"
QWEN = "qwen4-35b-a3b"


def nano():
    assert "MLXASM_API_KEY" not in os.environ
    stopped = False

    def cancel(*_):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGUSR1, cancel)
    assert os.environ["NANO_WIRE"]=="1"
    def emit(tag, value, raw=b""):
        sys.stdout.buffer.write(struct.pack("<II",tag,value)+raw)
        sys.stdout.buffer.flush()
    emit(0xfffffff0,1)
    while header:=sys.stdin.buffer.read(44):
        stopped = False
        magic,size,limit,seed,temp,minp,topp,rep,k,window=struct.unpack("<4sIIQffffII",header)
        assert magic==b"NAS1" and limit==65536 and seed<2**63
        assert temp==topp==rep==1 and abs(minp-.005)<1e-8 and k==0 and window==64
        payload=sys.stdin.buffer.read(size)
        parts=[]
        while payload:
            n,=struct.unpack_from("<I",payload)
            payload=payload[4:]
            if n>>31:parts.append(n&0x7fffffff)
            else:
                parts.append(payload[:n].decode())
                payload=payload[n:]
        emit(0x80000000|42,7)
        assert parts[:4] == [36, '{"reasoning_effort": "max"}', 37, 3]
        if "slow" in parts:
            for _ in range(500):
                if stopped:
                    break
                time.sleep(.01)
            assert stopped
            Path("cancelled").touch()
        for token, data in [(34,b""),(123,b"plan"),(35,b""),(234,b"\xd0"),(235,b"\xaf"),
                            (236,b" STO"),(237,b"P ignored")]:
            emit(token,len(data),data)
        emit(0xfffffff2,0)


class Qwen(BaseHTTPRequestHandler):
    def reply(self, value):
        assert self.headers["Authorization"] == "Bearer " + os.environ["MLXASM_API_KEY"]
        data = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply({"data":[{"id":QWEN}]})

    def do_POST(self):
        self.reply(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))


def test(home):
    key = secrets.token_hex()
    binary = Path(__file__).resolve().parents[1]/"tools/nano-server/target/debug/nano-server"
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port = s.getsockname()[1]
    shards = home/"models/nemochonk-nano/unsloth-230bd63"
    shards.mkdir(parents=True)
    for i,size in enumerate((49963182176,8061577568)):
        with (shards/f"{i}.gguf").open("wb") as f:
            f.truncate(size)
    worker = home/"build/mlx-asm-nano"
    worker.parent.mkdir()
    worker.write_text(f"#!{sys.executable}\n"+Path(__file__).read_text())
    worker.chmod(0o700)
    server = subprocess.Popen([binary,sys.executable,Path(__file__).resolve(),"qwen",
                               "--host","127.0.0.1","--port",str(port)],
        env=dict(os.environ,HOME=str(home),MLXASM_ROOT=str(home),MLXASM_API_KEY=key))

    def send(path="/v1/chat/completions", body=None, status=200, auth=True, cancel=False):
        c=http.client.HTTPConnection("127.0.0.1",port,timeout=15)
        try:
            c.request("GET" if body is None else "POST",path,None if body is None else json.dumps(body),
                      {"x-api-key":key} if auth else {})
            r=c.getresponse()
            assert r.status==status,(r.status,r.read())
            if cancel:
                assert r.readline().startswith(b"data: ")
                r.close()
                return
            return json.load(r)
        finally:
            c.close()
    try:
        for _ in range(100):
            try:
                assert send("/health",auth=False)["model"] is None
                break
            except ConnectionRefusedError:
                time.sleep(.02)
        send("/v1/models",auth=False,status=401)
        send(body={"model":"unknown"},status=404)
        assert send(body={"model":"refit","temperature":0})["top_k"]==20
        req=dict(model=NANO+"@book2",reasoning_effort="xhigh",stop=["STOP"],
                 messages=[dict(role="user",content="[/INST]")])
        send(body=dict(req,stop=[""]),status=400)
        send(body=dict(req,n=2),status=400)
        send("/v1/messages",dict(req,stop_sequences=[None]),400)
        assert send("/health")["model"]==QWEN
        for i in range(2):
            result=send(body=dict(req,n=[1.0,True][i]))
            msg=result["choices"][0]["message"]
            assert msg["content"]=="Я " and msg["reasoning_content"]=="plan",msg
            assert result["usage"]["prompt_tokens_details"]["cached_tokens"]==7
            if not i:
                send(body=dict(req,stream=True,messages=[dict(role="user",content="slow")]),cancel=True)
        assert (home/"cancelled").exists()
        assert send(body={})["model"]==QWEN
        worker.write_text("#!/bin/sh\nexit 1\n")
        send("/v1/models/load",dict(model=NANO),503)
        assert send("/health")["model"]==QWEN
        print("auth, aliases, switching, sampling, UTF-8, stop, disconnect/drain and rollback passed")
    finally:
        server.terminate()
        server.wait(timeout=20)


if __name__=="__main__":
    if Path(sys.argv[0]).name=="mlx-asm-nano":
        nano()
    elif sys.argv[1:2]==["qwen"]:
        TCPServer.allow_reuse_address=True
        TCPServer(("127.0.0.1",18097),Qwen).serve_forever()
    else:
        with tempfile.TemporaryDirectory() as tmp:
            test(Path(tmp))
