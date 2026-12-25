"""Model switching with fake workers and fake host probes; no weights or GPU.

nano_opt_switch.sh builds the servers from a copy in which the private port
and the three host probes point at this test. argv: old binary, new binary,
or --guards binary (exit status only, used for the mutants).
"""
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

NANO = "nemochonk-nano-95b-a7b"
QWEN = "qwen4-35b-a3b"


def worker(kind, box):
    """Logs its lifetime; the flock is the 'one heavy process' invariant."""
    import fcntl
    def log(what):
        with (box/"log").open("a") as f:
            f.write(f"{time.monotonic()} {kind} {what}\n")
    lock = (box/"heavy").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        log("OVERLAP")
        sys.exit(3)
    (box/"pid").write_text(str(os.getpid()))
    log("start")
    def term(*_):
        time.sleep(float((box/"exit").read_text()))
        log("exit")
        os._exit(0)
    mode = (box/kind).read_text()
    if mode == "stubborn":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    else:
        signal.signal(signal.SIGTERM, term)
    if mode == "crash":
        time.sleep(.05)
        log("crash")
        os._exit(1)
    time.sleep(float((box/"load").read_text()))
    if kind == "nano":
        log("ready")
        sys.stdout.buffer.write(struct.pack("<II", 0xfffffff0, 1))
        sys.stdout.buffer.flush()
        while sys.stdin.buffer.read(1):
            pass
        while True:   # short naps: a signal just before a long one would wait for it
            time.sleep(.01)
    first = [mode == "wrong"]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass
        def do_GET(self):
            ok = self.headers["Authorization"] == "Bearer "+os.environ["MLXASM_API_KEY"]
            assert ok
            data = json.dumps({"data": [{"id": "other" if first[0] else QWEN}]}).encode()
            if first[0]:
                first[0] = False
                log("wrong")
            else:
                log("right")
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
    HTTPServer.allow_reuse_address = True
    server = HTTPServer(("127.0.0.1", int(os.environ["SWITCH_PORT"])), Handler)
    log("ready")
    server.serve_forever()


class Bench:
    def __init__(self, binary, home):
        self.home = home
        self.box = home/"box"
        self.box.mkdir()
        with socket.socket() as a, socket.socket() as b:
            a.bind(("127.0.0.1", 0))
            b.bind(("127.0.0.1", 0))
            self.port, private = a.getsockname()[1], b.getsockname()[1]
        shards = home/"models/nemochonk-nano/unsloth-230bd63"
        shards.mkdir(parents=True)
        for i, size in enumerate((49963182176, 8061577568)):
            with (shards/f"{i}.gguf").open("wb") as f:
                f.truncate(size)
        (home/"build").mkdir()
        me = Path(__file__).resolve()
        for path, body in {
            "build/mlx-asm-nano": f'exec {sys.executable} {me} --worker nano {self.box}',
            "pmset": f'/bin/sleep .005; cat {self.box}/therm',
            "ps": f'''/bin/sleep .02
if [ "$2" = pid,rss,comm ]; then
    echo "PID RSS COMM"
    sed 's/^/1 /' {self.box}/ps
    pid=$(cat {self.box}/pid 2>/dev/null)
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
        echo "$pid 99000000 /path with spaces/mlx-asm"
    fi
else
    echo "RSS COMM"
    cat {self.box}/ps
fi''',
        }.items():
            (home/path).write_text(f"#!/bin/sh\n{body}\n")
            (home/path).chmod(0o700)
        self.put(therm="Note: No thermal warning level has been recorded\n", ps="1024 /sbin/launchd\n",
                 pressure="1", load=".3", exit=".05", nano="ok", qwen="ok", log="")
        self.server = subprocess.Popen(
            [binary, sys.executable, str(me), "--worker", "qwen", str(self.box),
             "--host", "127.0.0.1", "--port", str(self.port)], stderr=subprocess.DEVNULL,
            env=dict(HOME=str(home), MLXASM_ROOT=str(home), MLXASM_API_KEY="k", SWITCH_PORT=str(private),
                     SWITCH_BOX=str(home), PATH="/usr/bin:/bin"))
        for _ in range(250):
            try:
                self.health()
                return
            except ConnectionRefusedError:
                time.sleep(.02)
        raise AssertionError("server did not start")

    def put(self, **files):
        for name, text in files.items():
            (self.box/name).write_text(text)

    def health(self):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        c.request("GET", "/health")
        v = json.load(c.getresponse())
        c.close()
        return v["model"], v["loading"]

    def load(self, model, status=200):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        begin = time.monotonic()
        c.request("POST", "/v1/models/load", json.dumps({"model": model}), {"x-api-key": "k"})
        r = c.getresponse()
        r.read()
        c.close()
        end = time.monotonic()
        assert r.status == status, (model, r.status)
        return begin, end

    def events(self):
        rows = [x.split() for x in (self.box/"log").read_text().splitlines()]
        return [(float(t), k, w) for t, k, w in rows]

    def names(self):
        rows = [k+":"+w for _, k, w in self.events()]
        return rows if "qwen:wrong" in rows else [x for x in rows if x != "qwen:right"]

    def close(self):
        self.server.terminate()
        self.server.wait(timeout=30)
        names = self.names()
        assert not any("OVERLAP" in n for n in names), names


def guards(binary):
    def session(body):
        with tempfile.TemporaryDirectory() as tmp:
            b = Bench(binary, Path(tmp))
            try:
                body(b)
            finally:
                b.close()

    def switching(b):
        for m in (QWEN, NANO, QWEN, QWEN, NANO):
            b.load(m)
            assert b.health() == (m, None)
        assert b.names() == ["qwen:start", "qwen:ready", "qwen:exit", "nano:start", "nano:ready", "nano:exit",
                             "qwen:start", "qwen:ready", "qwen:exit", "nano:start", "nano:ready"]

    def blocked(name, bad):
        def body(b):
            good = (b.box/name).read_text()
            for m in (QWEN, NANO):
                b.put(**{name: bad}, log="")
                b.load(m, 503)
                assert b.names() == [] and b.health() == (None, None), (name, bad)
                b.put(**{name: good})
            b.load(NANO)
            assert b.health() == (NANO, None)
        return body

    def recovers(b):   # the probe fails once: the old model must come back
        for old, new in ((QWEN, NANO), (NANO, QWEN)):
            b.load(old)
            b.put(log="")
            b.put(**{new.split("-")[0].replace("nemochonk", "nano").replace("qwen4", "qwen"): "crash"})
            b.load(new, 503)
            assert b.health() == (old, None)
            o, n = ("qwen", "nano") if old == QWEN else ("nano", "qwen")
            assert b.names() == [f"{o}:exit", f"{n}:start", f"{n}:crash", f"{o}:start", f"{o}:ready"], b.names()
            b.put(nano="ok", qwen="ok")

    def wrong(b):      # a reply without our model is not readiness
        b.put(qwen="wrong")
        b.load(QWEN)
        assert b.names() == ["qwen:start", "qwen:ready", "qwen:wrong", "qwen:right"]

    def crashed(b):    # exit while the port is still closed is noticed
        b.put(qwen="crash", load="5")
        begin, end = b.load(QWEN, 503)
        assert end-begin < 20 and b.health() == (None, None)

    def stubborn(b):   # SIGTERM ignored: SIGKILL after 15 s, then load
        b.put(qwen="stubborn")
        b.load(QWEN)
        begin, end = b.load(NANO)
        assert 14.9 < end-begin < 18 and b.health() == (NANO, None)

    def occupied(b):   # foreign listener on the private port
        port = int(subprocess.check_output(["/bin/ps", "-Eww", "-p", str(b.server.pid)], text=True)
                   .split("SWITCH_PORT=")[1].split()[0])
        with socket.socket() as s:
            s.bind(("127.0.0.1", port))
            s.listen()
            b.load(QWEN, 503)
            assert b.names() == []

    def keep_running(b):
        for old, new in ((QWEN, NANO), (NANO, QWEN)):
            b.load(old)
            for key, bad in (("pressure","2"), ("therm","warning"), ("ps","10 /foreign/mlx-asm\n"),
                             ("ps","99000000 /foreign/app\n"), ("ps","bad row\n")):
                good = (b.box/key).read_text()
                b.put(log="", **{key: bad})
                b.load(new, 503)
                assert b.health() == (old, None)
                b.load(old)
                assert not b.names(), (old, key, b.names())
                b.put(**{key: good})

    cases = [switching, recovers, wrong, crashed, stubborn, occupied]
    if Path(binary).name != "old":
        cases.append(keep_running)
    cases += [blocked(*x) for x in [
        ("pressure", "2"), ("pressure", "4"), ("therm", "Thermal warning level: 1\n"),
        ("ps", "9000000 /Applications/Big\n"), ("ps", "junk /x\n"),
        ("ps", "10 /x/mlx-asm\n"), ("ps", "10 /x/mlx-asm-nano\n"), ("ps", "10 llama-server\n")]]
    errors = []
    def run(f):
        try:
            session(f)
        except BaseException as e:
            errors.append((f.__name__, repr(e)))
    threads = [threading.Thread(target=run, args=(f,)) for f in cases]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        print(errors)
        sys.exit(1)
    return len(cases)


def timing(binary, rounds=20):
    """Gaps owned by the server: reaped -> next spawn, ready -> answered."""
    gaps = {k: [] for k in ("exit→start Nano", "ready→reply Nano", "exit→start Qwen", "ready→reply Qwen")}
    with tempfile.TemporaryDirectory() as tmp:
        b = Bench(binary, Path(tmp))
        try:
            b.load(QWEN)
            for i in range(rounds):
                # Spread readiness over the old 250 ms polling period.
                b.put(load=str(.3+.25*i/rounds))
                for m, name in ((NANO, "Nano"), (QWEN, "Qwen")):
                    b.put(log="")
                    end = b.load(m)[1]
                    t = {w: x for x, _, w in b.events()}
                    gaps["exit→start "+name].append(1000*(t["start"]-t["exit"]))
                    gaps["ready→reply "+name].append(1000*(end-t["ready"]))
        finally:
            b.close()
    return gaps


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        worker(sys.argv[2], Path(sys.argv[3]))
    elif sys.argv[1] == "--guards":
        print(guards(sys.argv[2]), "guard, rollback and exclusivity cases passed")
    else:
        old, new = timing(sys.argv[1]), timing(sys.argv[2])
        for k in old:
            a, b = old[k], new[k]
            print(f"{k}: median {statistics.median(a):.1f} -> {statistics.median(b):.1f} ms, "
                  f"max {max(a):.1f} -> {max(b):.1f} ms")
