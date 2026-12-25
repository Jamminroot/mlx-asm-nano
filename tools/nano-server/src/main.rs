mod engine;
mod output;
mod request;
mod wire;

use axum::{
    body::{to_bytes, Body},
    extract::{Request, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    Json, Router,
};
use serde_json::{json, Value};
use std::{
    env,
    sync::{Arc, RwLock},
};
use subtle::ConstantTimeEq;
use tokio::sync::{mpsc, oneshot};

const NANO: &str = "nemochonk-nano-95b-a7b";
const QWEN: &str = "qwen4-35b-a3b";
const MAX_BODY: usize = 16 * 1024 * 1024;
type Model = &'static str;
type Status = Arc<RwLock<(Option<Model>, Option<Model>)>>;
struct App {
    key: String,
    status: Status,
    jobs: mpsc::Sender<Job>,
}
struct Job {
    model: Model,
    body: Value,
    path: String,
    version: Option<axum::http::HeaderValue>,
    reply: oneshot::Sender<Response>,
}
fn resolve(name: &Value) -> Option<Model> {
    if name.is_null() {
        return Some(QWEN);
    }
    let name = name.as_str()?.to_ascii_lowercase();
    match name.strip_suffix("@book2").unwrap_or(&name) {
        QWEN | "mlx-asm-qwen4" | "refit" => Some(QWEN),
        NANO
        | "mistral-5-nano"
        | "nemochonk-nano-95b-a7b-preview"
        | "mistralai/nemochonk-nano-95b-a7b-preview"
        | "mlx-asm-nemochonk" => Some(NANO),
        _ => None,
    }
}
fn prepare(model: Model, body: &mut Value) {
    body["model"] = json!(model);
    let effort = body["reasoning_effort"].as_str().unwrap_or_default();
    let defaults = if model == NANO {
        if let Some(x) = match effort {
            "xhigh" | "max" => Some("max"),
            "off" | "none" => Some("low"),
            "medium" => Some("high"),
            _ => None,
        } {
            body["reasoning_effort"] = json!(x);
        }
        body.as_object_mut().unwrap().remove("enable_thinking");
        json!({"temperature":1.0,"top_p":1.0,"top_k":0,"min_p":0.005,"repeat_penalty":1.0,"parallel_tool_calls":true})
    } else {
        let enabled =
            body["enable_thinking"].as_bool().unwrap_or(true) && !matches!(effort, "off" | "none");
        if effort == "max" {
            body["reasoning_effort"] = json!("xhigh")
        }
        if !enabled {
            return;
        }
        if body.get("chat_template_kwargs").is_none() && body.get("reasoning_effort").is_none() {
            body["reasoning_effort"] = json!("high")
        }
        json!({"temperature":1.0,"top_p":0.95,"top_k":20,"min_p":0.0})
    };
    for (k, v) in defaults.as_object().unwrap() {
        if body.get(k).is_none() {
            body[k] = v.clone()
        }
    }
}
fn error(code: StatusCode, msg: &str) -> Response {
    (code, Json(json!({"error":{"message":msg}}))).into_response()
}
fn auth(headers: &HeaderMap, key: &str) -> bool {
    let bearer = headers
        .get("authorization")
        .and_then(|v| v.as_bytes().strip_prefix(b"Bearer "))
        .unwrap_or_default();
    let api = headers
        .get("x-api-key")
        .map(|v| v.as_bytes())
        .unwrap_or_default();
    bool::from(bearer.ct_eq(key.as_bytes()) | api.ct_eq(key.as_bytes()))
}
async fn route(State(app): State<Arc<App>>, req: Request) -> Response {
    let path = req.uri().path().trim_end_matches('/').to_owned();
    let (active, loading) = *app.status.read().unwrap();
    let get = req.method() == "GET";
    if get && matches!(path.as_str(), "" | "/index.html") {
        return axum::response::Html(include_str!("../../studio.html")).into_response();
    }
    if get && path == "/health" {
        return Json(json!({"status":"ok","model":active,"loading":loading,"engine":if active.is_some(){"mlx-asm"}else{"idle"},
            "max_ctx":match active{Some(QWEN)=>524288,Some(NANO)=>65536,_=>0},"tools":true,"vision":false})).into_response();
    }
    if !auth(req.headers(), &app.key) {
        return error(StatusCode::UNAUTHORIZED, "Invalid API key");
    }
    if get && path == "/v1/models" {
        let data=[(QWEN,524288),(NANO,65536)].map(|(m,n)|
            json!({"id":m,"object":"model","owned_by":"local","loaded":active==Some(m),"meta":{"n_ctx":n}}));
        return Json(json!({"object":"list","data":data})).into_response();
    }
    if req.method() != "POST"
        || !matches!(
            path.as_str(),
            "/v1/messages" | "/chat/completions" | "/v1/chat/completions" | "/v1/models/load"
        )
    {
        return error(StatusCode::NOT_FOUND, "Unknown endpoint");
    }
    let version = req.headers().get("anthropic-version").cloned();
    let data = match tokio::time::timeout(
        std::time::Duration::from_secs(30),
        to_bytes(req.into_body(), MAX_BODY),
    )
    .await
    {
        Ok(Ok(d)) if !d.is_empty() => d,
        _ => return error(StatusCode::PAYLOAD_TOO_LARGE, "Invalid body size"),
    };
    let mut body = match serde_json::from_slice::<Value>(&data) {
        Ok(v) if v.is_object() => v,
        _ => return error(StatusCode::BAD_REQUEST, "Invalid JSON"),
    };
    let Some(model) = resolve(&body["model"]) else {
        return error(StatusCode::NOT_FOUND, "Unknown model; see /v1/models");
    };
    if path != "/v1/messages" {
        prepare(model, &mut body)
    }
    let (reply, rx) = oneshot::channel();
    if app
        .jobs
        .send(Job {
            model,
            body,
            path,
            version,
            reply,
        })
        .await
        .is_ok()
    {
        if let Ok(r) = rx.await {
            return r;
        }
    }
    error(StatusCode::SERVICE_UNAVAILABLE, "Backend unavailable")
}

#[tokio::main(worker_threads = 2)]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let key = env::var("MLXASM_API_KEY")?;
    if key.is_empty() {
        return Err("Missing server key".into());
    }
    let mut args: Vec<_> = env::args().skip(1).collect();
    let mut replace = |key: &str, new: &str| -> Result<String, &str> {
        let i = args
            .iter()
            .position(|a| a == key)
            .ok_or("Missing host or port")?;
        Ok(std::mem::replace(
            args.get_mut(i + 1).ok_or("Missing value")?,
            new.into(),
        ))
    };
    let host = replace("--host", "127.0.0.1")?;
    let port = replace("--port", "18097")?.parse::<u16>()?;
    let listener = tokio::net::TcpListener::bind((host.as_str(), port)).await?;
    let (jobs, rx) = mpsc::channel(16);
    let status = Status::default();
    let mut engine = engine::Engine::new(args, status.clone())?;
    let app = Router::new()
        .fallback(route)
        .layer(axum::middleware::map_response(
            |mut r: Response| async move {
                r.headers_mut()
                    .insert("cache-control", "no-store".parse().unwrap());
                r
            },
        ))
        .with_state(Arc::new(App { key, status, jobs }));
    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    tokio::select! {
        result=axum::serve(listener,app)=>result?,
        _=engine.run(rx)=>(),
        _=term.recv()=>(),
        _=tokio::signal::ctrl_c()=>(),
    }
    engine.stop().await;
    Ok(())
}
