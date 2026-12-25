use super::*;
use crate::wire::Frame;
use std::{
    io,
    path::PathBuf,
    process::Stdio,
    time::{Duration, Instant},
};
use tokio::{
    io::AsyncWriteExt,
    process::{Child, ChildStdin, ChildStdout, Command},
    time::{sleep, timeout},
};
use tokio_stream::wrappers::ReceiverStream;
type Result<T> = io::Result<T>;
const LOCAL: &str = "http://127.0.0.1:18097";
const WAIT: Duration = Duration::from_secs(1200);
const POLL: Duration = Duration::from_millis(20);
type Frames = wire::Reader<ChildStdout>;
type Sender = mpsc::Sender<Result<Vec<u8>>>;

// Only this actor owns a process. Never release the slot between sending
// SIGUSR1 and consuming the matching "done" frame.
pub struct Engine {
    args: Vec<String>,
    root: PathBuf,
    home: PathBuf,
    status: Status,
    client: reqwest::Client,
    secret: String,
    child: Option<Child>,
    input: Option<ChildStdin>,
    frames: Option<Frames>,
}
fn signal(child: &Child, sig: i32) {
    if let Some(pid) = child.id() {
        // Child is owned, unreaped, and cannot be reused until wait/try_wait.
        unsafe {
            libc::kill(pid as libc::pid_t, sig);
        }
    }
}
async fn check(cmd: &str, args: &[&str]) -> Result<String> {
    let out = timeout(
        Duration::from_secs(5),
        Command::new(cmd)
            .args(args)
            .env_remove("MLXASM_API_KEY")
            .env_remove("OMLX_API_KEY")
            .kill_on_drop(true)
            .output(),
    )
    .await??;
    if !out.status.success() {
        return Err(io::Error::other("host check failed"));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}
#[link(name = "IOKit", kind = "framework")]
unsafe extern "C" {
    fn IOPMGetThermalWarningLevel(level: *mut u32) -> i32;
}
async fn thermal_check() -> Result<()> {
    let status = timeout(
        Duration::from_secs(5),
        tokio::task::spawn_blocking(|| {
            let mut level = 0u32;
            // IOPMLib takes a writable uint32_t, valid for this call.
            unsafe { IOPMGetThermalWarningLevel(&mut level) }
        }),
    )
    .await??;
    // pmset reports "No thermal warning" only for kIOReturnNotFound.
    // Even a recorded level of zero is distinct from no recorded level.
    if status != 0xe00002f0_u32 as i32 {
        return Err(io::Error::other("memory pressure or thermal warning"));
    }
    Ok(())
}
async fn safe(owned: Option<u32>) -> Result<()> {
    let mut pressure = 0i32;
    let mut len = size_of_val(&pressure);
    // Darwin publishes this sysctl as a native int.
    let rc = unsafe {
        libc::sysctlbyname(
            c"kern.memorystatus_vm_pressure_level".as_ptr(),
            (&mut pressure as *mut i32).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || pressure != 1 {
        return Err(io::Error::other("memory pressure or thermal warning"));
    }
    // Only preflight may exclude the still-owned, unreaped worker.
    let ((), ps) = tokio::try_join!(thermal_check(), check("/bin/ps", &["-axo", "pid,rss,comm"]))?;
    let mut processes = ps.lines().skip(1).peekable();
    if processes.peek().is_none() {
        return Err(io::Error::other("empty process list"));
    }
    for line in processes {
        let (pid, rest) = line
            .trim()
            .split_once(char::is_whitespace)
            .ok_or_else(|| io::Error::other("process list"))?;
        let pid = pid.parse::<u32>().map_err(io::Error::other)?;
        if owned == Some(pid) {
            continue;
        }
        let (rss, exe) = rest
            .trim_start()
            .split_once(char::is_whitespace)
            .ok_or_else(|| io::Error::other("process list"))?;
        if rss.parse::<u64>().unwrap_or(u64::MAX) > 8 * 1024 * 1024
            || matches!(
                exe.trim().rsplit('/').next(),
                Some("mlx-asm" | "mlx-asm-nano" | "llama-server")
            )
        {
            return Err(io::Error::other("another large process is active"));
        }
    }
    Ok(())
}
async fn frame(lines: &mut Frames) -> Result<Frame> {
    timeout(WAIT, lines.next()).await?
}
fn stream(reply: oneshot::Sender<Response>, code: StatusCode, mime: &str) -> Sender {
    let (tx, rx) = mpsc::channel(16);
    let response = Response::builder()
        .status(code)
        .header("content-type", mime)
        .body(Body::from_stream(ReceiverStream::new(rx)))
        .unwrap();
    let _ = reply.send(response);
    tx
}
impl Engine {
    pub fn new(args: Vec<String>, status: Status) -> Result<Self> {
        let home = PathBuf::from(env::var_os("HOME").ok_or_else(|| io::Error::other("HOME"))?);
        let root = env::var_os("MLXASM_ROOT")
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join("DEV/mlx-asm"));
        let mut nonce = [0; 24];
        getrandom::fill(&mut nonce).map_err(|_| io::Error::other("random source"))?;
        let secret = nonce.iter().map(|b| format!("{b:02x}")).collect();
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(WAIT)
            .build()
            .map_err(io::Error::other)?;
        Ok(Self {
            args,
            status,
            home,
            root,
            secret,
            client,
            child: None,
            input: None,
            frames: None,
        })
    }
    pub async fn stop(&mut self) {
        self.status.write().unwrap().0 = None;
        self.frames = None;
        self.input = None;
        if let Some(child) = self.child.as_mut() {
            signal(child, libc::SIGTERM);
            if !matches!(
                timeout(Duration::from_secs(15), child.wait()).await,
                Ok(Ok(_))
            ) {
                let _ = child.kill().await;
            }
        }
        self.child = None;
    }
    fn command(&self, m: Model) -> Result<Command> {
        let mut cmd = if m == NANO {
            if std::env::var_os("NANO_MTP_ONLY").is_some() {
                let path = std::env::var_os("NANO_MTP_PATH")
                    .ok_or_else(|| io::Error::other("missing MTP path"))?;
                let file = std::fs::File::open(path)?.metadata()?;
                if !file.is_file() || file.len() != 59_897_383_776 {
                    return Err(io::Error::other("incomplete MTP GGUF"));
                }
            }
            let mut shards =
                std::fs::read_dir(self.home.join("models/nemochonk-nano/unsloth-230bd63"))?
                    .map(|e| e.map(|x| x.path()))
                    .collect::<Result<Vec<_>>>()?;
            shards.retain(|p| p.extension().is_some_and(|s| s == "gguf"));
            shards.sort();
            if shards.len() != 2
                || shards[0].metadata()?.len() != 49963182176
                || shards[1].metadata()?.len() != 8061577568
            {
                return Err(io::Error::other("incomplete GGUF"));
            }
            let bin = self.root.join("build/mlx-asm-nano");
            bin.metadata()?;
            let mut c = Command::new(bin);
            c.args(shards)
                .env("NANO_WIRE", "1")
                .current_dir(&self.root)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped());
            c
        } else {
            if self.args.len() < 2 || !std::path::Path::new(&self.args[1]).is_file() {
                return Err(io::Error::other("missing Qwen weights"));
            }
            let mut c = Command::new(&self.args[0]);
            c.args(&self.args[1..]).stdin(Stdio::null());
            c
        };
        cmd.kill_on_drop(true)
            .env_remove("OMLX_API_KEY")
            .env_remove("MLXASM_API_KEY");
        if m == QWEN {
            cmd.env("MLXASM_API_KEY", &self.secret);
        }
        Ok(cmd)
    }
    async fn launch(&mut self, m: Model) -> Result<()> {
        let mut cmd = self.command(m)?;
        self.status.write().unwrap().1 = Some(m);
        self.stop().await;
        safe(None).await?;
        if m == QWEN {
            drop(tokio::net::TcpListener::bind("127.0.0.1:18097").await?)
        }
        self.child = Some(cmd.spawn()?);
        let child = self.child.as_mut().unwrap();
        if m == NANO {
            // Child::wait closes any attached stdin when first polled,
            // including in the losing branch of the idle select below.
            self.input = child.stdin.take();
            let mut lines = Frames::new(child.stdout.take().unwrap());
            if frame(&mut lines).await? != Frame::Ready {
                return Err(io::Error::other("Nano failed"));
            }
            self.frames = Some(lines);
        } else {
            let (client, secret) = (&self.client, &self.secret);
            let ready = async {
                loop {
                    if let Ok(response) = client
                        .get(format!("{LOCAL}/v1/models"))
                        .bearer_auth(secret)
                        .timeout(Duration::from_secs(2))
                        .send()
                        .await
                    {
                        if response.status() == 200 {
                            let v: Value = serde_json::from_slice(
                                &response.bytes().await.map_err(io::Error::other)?,
                            )?;
                            if v["data"]
                                .as_array()
                                .is_some_and(|a| a.iter().any(|x| x["id"] == QWEN))
                            {
                                return Ok::<(), io::Error>(());
                            }
                        }
                    }
                    sleep(POLL).await;
                }
            };
            tokio::select! {
                biased;
                _ = child.wait() => return Err(io::Error::other("Qwen exited")),
                result = ready => result?,
            }
        }
        *self.status.write().unwrap() = (Some(m), None);
        Ok(())
    }
    async fn select(&mut self, m: Model) -> Result<()> {
        let prev = self.status.read().unwrap().0;
        if prev == Some(m)
            && self
                .child
                .as_mut()
                .is_some_and(|p| matches!(p.try_wait(), Ok(None)))
        {
            return Ok(());
        }
        // A known blocker would also prevent rollback. Keep the current
        // model usable, then repeat the full check after stop in launch().
        if prev != Some(m) {
            if let Some(pid) = self.child.as_ref().and_then(Child::id) {
                safe(Some(pid)).await?;
            }
        }
        let result = timeout(Duration::from_secs(180), self.launch(m))
            .await
            .unwrap_or_else(|e| Err(e.into()));
        if result.is_err() && self.status.read().unwrap().1.is_some() {
            self.stop().await;
            if let Some(old) = prev {
                if !matches!(
                    timeout(Duration::from_secs(180), self.launch(old)).await,
                    Ok(Ok(()))
                ) {
                    self.stop().await
                }
            }
            self.status.write().unwrap().1 = None;
        }
        result
    }
    pub async fn run(&mut self, mut jobs: mpsc::Receiver<Job>) {
        loop {
            let job = tokio::select! {
                j=jobs.recv()=>match j{Some(j)=>j,None=>return},
                _=async{self.child.as_mut().unwrap().wait().await},if self.child.is_some()=>{self.stop().await;continue}
            };
            if job.reply.is_closed() {
                continue;
            }
            // Validate the complete Nano request before evicting Qwen.
            if job.model == NANO && job.path != "/v1/models/load" {
                if let Err(e) = self.nano(job).await {
                    eprintln!("Nano pipe: {e}");
                    self.stop().await
                }
                continue;
            }
            if let Err(e) = self.select(job.model).await {
                eprintln!("load {}: {e}", job.model);
                let _ = job
                    .reply
                    .send(error(StatusCode::SERVICE_UNAVAILABLE, "Model unavailable"));
                continue;
            }
            if job.reply.is_closed() {
                continue;
            }
            if job.path == "/v1/models/load" {
                let _ = job
                    .reply
                    .send(Json(json!({"model":job.model,"loaded":true})).into_response());
            } else {
                self.proxy(job).await
            }
        }
    }
    async fn proxy(&self, mut job: Job) {
        let path = if job.path == "/chat/completions" {
            "/v1/chat/completions"
        } else {
            &job.path
        };
        let mut req = self
            .client
            .post(format!("{LOCAL}{path}"))
            .bearer_auth(&self.secret)
            .header("content-type", "application/json")
            .body(job.body.to_string());
        if let Some(v) = job.version {
            req = req.header("anthropic-version", v)
        }
        let mut res = tokio::select! {
            _=job.reply.closed()=>return,
            r=req.send()=>match r{Ok(r)=>r,Err(_)=>{let _=job.reply.send(error(StatusCode::BAD_GATEWAY,"Backend unavailable"));return}}
        };
        let tx = stream(
            job.reply,
            res.status(),
            res.headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("application/json"),
        );
        loop {
            tokio::select! {
                _=tx.closed()=>return,
                chunk=res.chunk()=>match chunk{
                    Ok(Some(c))=>if tx.send(Ok(c.to_vec())).await.is_err(){return},
                    Ok(None)=>return,
                    Err(e)=>{let _=tx.send(Err(io::Error::other(e))).await;return}
                }
            }
        }
    }
    async fn nano(&mut self, job: Job) -> Result<()> {
        let claude = job.path == "/v1/messages";
        let wire = match request::request(&job.body, claude).and_then(wire::encode) {
            Ok(v) => v,
            Err(msg) => {
                let _ = job.reply.send(error(StatusCode::BAD_REQUEST, &msg));
                return Ok(());
            }
        };
        if job
            .body
            .get("n")
            .is_some_and(|v| v.as_f64() != Some(1.0) && v != true)
        {
            let _ = job.reply.send(error(
                StatusCode::BAD_REQUEST,
                "Single-sequence backend requires n=1",
            ));
            return Ok(());
        }
        let mut out = match output::Output::prepare(&job.body, claude) {
            Ok(o) => o,
            Err(msg) => {
                let _ = job.reply.send(error(StatusCode::BAD_REQUEST, &msg));
                return Ok(());
            }
        };
        if job.reply.is_closed() {
            return Ok(());
        }
        if let Err(e) = self.select(NANO).await {
            eprintln!("load {NANO}: {e}");
            let _ = job
                .reply
                .send(error(StatusCode::SERVICE_UNAVAILABLE, "Model unavailable"));
            return Ok(());
        }
        if job.reply.is_closed() {
            return Ok(());
        }
        let begin = Instant::now();
        let child = self.child.as_mut().unwrap();
        let lines = self.frames.as_mut().unwrap();
        let input = self
            .input
            .as_mut()
            .ok_or_else(|| io::Error::other("worker stdin"))?;
        timeout(WAIT, input.write_all(&wire)).await??;
        let (prompt, cached) = match frame(lines).await? {
            Frame::Meta(p, c) => (u64::from(p), u64::from(c)),
            Frame::Error(msg) => {
                let _ = job.reply.send(error(StatusCode::BAD_REQUEST, msg));
                return Ok(());
            }
            _ => return Err(io::Error::other("expected request metadata")),
        };
        out.set_meta(prompt, cached);
        let mut reply = Some(job.reply);
        let mut tx = None;
        if job.body["stream"] == true {
            let sender = stream(reply.take().unwrap(), StatusCode::OK, "text/event-stream");
            let _ = sender.send(Ok(out.start())).await;
            tx = Some(sender);
        }
        let mut first = None;
        let mut count = 0u64;
        let mut stopped = false;
        loop {
            let e = tokio::select! {
                _=async{match &tx{Some(t)=>t.closed().await,None=>reply.as_mut().unwrap().closed().await}}=>return cancel(child,lines).await,
                event=frame(lines)=>event?
            };
            if let Frame::Done(reason) = e {
                let end = Instant::now();
                let start = first.unwrap_or(end);
                let timings = json!({"prompt_per_second":prompt.saturating_sub(cached) as f64/(start-begin).as_secs_f64().max(0.0001),
                    "predicted_per_second":count.saturating_sub(1) as f64/(end-start).as_secs_f64().max(0.0001),"cache_n":cached});
                let data = out.finish(reason, timings);
                if let Some(t) = tx {
                    let _ = t.send(Ok(data)).await;
                } else {
                    let _ = reply
                        .unwrap()
                        .send(([("content-type", "application/json")], data).into_response());
                }
                return Ok(());
            }
            if stopped {
                continue;
            }
            first.get_or_insert_with(Instant::now);
            count += 1;
            let Frame::Token(id, bytes) = e else {
                return Err(io::Error::other("expected token"));
            };
            let (data, stop) = out.token(id, &bytes);
            if stop {
                stopped = true;
                signal(child, libc::SIGUSR1)
            }
            if let Some(t) = &tx {
                if !data.is_empty() && t.send(Ok(data)).await.is_err() {
                    return cancel(child, lines).await;
                }
            }
        }
    }
}
async fn cancel(child: &Child, lines: &mut Frames) -> Result<()> {
    signal(child, libc::SIGUSR1);
    timeout(Duration::from_secs(30), async {
        while !matches!(frame(lines).await?, Frame::Done(_)) {}
        Ok(())
    })
    .await?
}
