//! Chat request to the Metal worker's wire object. A port of request() and
//! anthropic() from tools/nano_api.py with tools/nano.jinja written out, which
//! bench/nano_request.sh compares. Where Python would stop on a TypeError or an
//! undefined template value, this returns an error too, in different words.
use serde_json::{json, Map, Value};
use std::fmt::Write;

type Res<T> = Result<T, String>;

const MEDIA: &str = "<__media_";
// Control tokens of the pinned template.
const EOS: u32 = 2;
const INST: u32 = 3;
const TOOLS: u32 = 5;
const RESULTS: u32 = 7;
const CALLS: u32 = 9;
const SYSTEM: u32 = 17;
const ARGS: u32 = 32;
const THINK: u32 = 34;
const SETTINGS: u32 = 36;

fn fail<T>(message: impl Into<String>) -> Res<T> {
    Err(message.into())
}

/// `v[key]`, with Python's KeyError text.
fn item<'a>(v: &'a Value, key: &str) -> Res<&'a Value> {
    match v {
        Value::Object(o) => o.get(key).ok_or_else(|| format!("'{key}'")),
        _ => fail(format!("Expected an object with '{key}'")),
    }
}

fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64() != Some(0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// The attribute if it is truthy, like `v.key or ...` in the template.
fn field<'a>(v: &'a Value, key: &str) -> Option<&'a Value> {
    v.get(key).filter(|x| truthy(Some(x)))
}

fn is(v: &Value, key: &str, text: &str) -> bool {
    v.get(key).and_then(Value::as_str) == Some(text)
}

/// A value being concatenated with a string.
fn text(v: Option<&Value>) -> Res<&str> {
    match v.and_then(Value::as_str) {
        Some(s) => Ok(s),
        None => fail("Expected text in message"),
    }
}

/// Iterate like Python, where only empty strings and objects are harmless.
fn list<'a>(v: &'a Value, name: &str) -> Res<&'a [Value]> {
    match v {
        Value::Array(a) => Ok(a),
        Value::String(_) | Value::Object(_) if !truthy(Some(v)) => Ok(&[]),
        _ => fail(format!("Expected a list in {name}")),
    }
}

/// Python equality: numbers and booleans compare by value.
fn equal(a: &Value, b: &Value) -> bool {
    fn integer(v: &Value) -> Option<i128> {
        match v {
            Value::Bool(b) => Some(*b as i128),
            Value::Number(n) => match (n.as_i64(), n.as_u64(), n.as_f64()) {
                (Some(i), _, _) => Some(i as i128),
                (_, Some(u), _) => Some(u as i128),
                (_, _, Some(f)) if f.fract() == 0.0 && f.abs() < 1e38 => Some(f as i128),
                _ => None,
            },
            _ => None,
        }
    }
    match (a, b) {
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(x, y)| equal(x, y))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| equal(v, w)))
        }
        _ => match (integer(a), integer(b)) {
            (Some(x), Some(y)) => x == y,
            _ => a == b,
        },
    }
}

/// Python's json.dumps(v, ensure_ascii=False).
fn dumps(v: &Value, out: &mut String) {
    fn string(s: &str, out: &mut String) {
        out.push('"');
        for c in s.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                '\u{8}' => out.push_str("\\b"),
                '\u{c}' => out.push_str("\\f"),
                c if c < ' ' => write!(out, "\\u{:04x}", c as u32).unwrap(),
                c => out.push(c),
            }
        }
        out.push('"');
    }
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) if n.is_f64() => {
            // Shortest digits, laid out like repr(float).
            let f = n.as_f64().unwrap();
            let e = format!("{f:e}");
            let (digits, exponent) = e.split_once('e').unwrap();
            let exponent: i32 = exponent.parse().unwrap();
            if (-4..16).contains(&exponent) {
                let start = out.len();
                write!(out, "{f}").unwrap();
                if !out[start..].contains('.') {
                    out.push_str(".0");
                }
            } else {
                let sign = if exponent < 0 { '-' } else { '+' };
                write!(out, "{digits}e{sign}{:02}", exponent.abs()).unwrap();
            }
        }
        Value::Number(n) => write!(out, "{n}").unwrap(),
        Value::String(s) => string(s, out),
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                dumps(x, out);
            }
            out.push(']');
        }
        Value::Object(o) => {
            out.push('{');
            for (i, (k, x)) in o.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                string(k, out);
                out.push_str(": ");
                dumps(x, out);
            }
            out.push('}');
        }
    }
}

/// Characters the Python version uses for control tokens inside the template.
fn reserved(v: &Value) -> bool {
    let found = |s: &str| s.contains(|c| ('\u{e000}'..='\u{e025}').contains(&c));
    match v {
        Value::String(s) => found(s),
        Value::Array(a) => a.iter().any(reserved),
        Value::Object(o) => o.iter().any(|(k, v)| found(k) || reserved(v)),
        _ => false,
    }
}

#[derive(Default)]
struct State {
    text: bool,
    img_first: bool,
}

/// Token ids and the text between them. Text can never become a token.
#[derive(Default)]
struct Prompt {
    parts: Vec<Value>,
    text: String,
}

impl Prompt {
    fn token(&mut self, id: u32) {
        if !self.text.is_empty() {
            self.parts
                .push(Value::String(std::mem::take(&mut self.text)));
        }
        self.parts.push(id.into());
    }

    fn content(&mut self, message: &Value, role: &str, state: &mut State, strip: bool) -> Res<()> {
        let mut sep = if state.text { "\n\n" } else { "" };
        match message.get("content") {
            Some(Value::String(c)) if matches!(role, "user" | "tool") && c.contains(MEDIA) => {
                let mut c = c.as_str();
                if state.img_first && c.ends_with("__>") {
                    c = c.split(MEDIA).next().unwrap();
                }
                if c.starts_with(MEDIA) {
                    sep = "";
                }
                if !c.is_empty() {
                    self.text += sep;
                    self.text += c;
                    state.text = !c.ends_with("__>");
                }
            }
            Some(Value::String(c)) if !c.is_empty() => {
                self.text += sep;
                self.text += if strip { c.trim_end_matches(' ') } else { c };
                state.text = true;
            }
            Some(Value::Array(parts)) => {
                let is_text = |p: &&Value| is(p, "type", "text") && field(p, "text").is_some();
                let mut left = if strip {
                    parts.iter().filter(is_text).count()
                } else {
                    0
                };
                for part in parts {
                    if is(part, "type", "text") {
                        if let Some(t) = field(part, "text") {
                            let t = text(Some(t))?;
                            self.text += sep;
                            self.text += if left == 1 {
                                t.trim_end_matches(' ')
                            } else {
                                t
                            };
                            left = left.saturating_sub(1);
                            sep = "";
                            state.text = true;
                        }
                    } else if is(part, "type", "thinking") && role == "assistant" {
                        let t = text(part.get("thinking"))?;
                        self.token(THINK);
                        self.text += t;
                        sep = "";
                        state.text = false;
                        if part.get("closed").is_none_or(|c| truthy(Some(c))) {
                            self.token(THINK + 1);
                        }
                    } else {
                        return fail(format!("Unsupported content for {role}"));
                    }
                }
            }
            Some(Value::Object(o)) if !o.is_empty() => {
                return fail(format!("Unsupported content for {role}"))
            }
            c if truthy(c) && !matches!(c, Some(Value::String(_))) => {
                return fail("Expected text content")
            }
            _ => {}
        }
        Ok(())
    }

    /// Tools and settings, before the first user message.
    fn preamble(&mut self, body: &Value) -> Res<()> {
        if let Some(tools) = field(body, "tools").filter(|_| !is(body, "tool_choice", "none")) {
            self.token(TOOLS);
            self.text.push('[');
            for (i, tool) in list(tools, "tools")?.iter().enumerate() {
                let f = tool.get("function");
                let Some(name) = f.and_then(|f| f.get("name")) else {
                    return fail("Expected a function name in tools");
                };
                let f = f.unwrap();
                let description = field(f, "description")
                    .cloned()
                    .unwrap_or_else(|| json!(""));
                let parameters = field(f, "parameters").cloned().unwrap_or_else(|| json!({}));
                if i > 0 {
                    self.text += ", ";
                }
                let spec = json!({"type": "function", "function":
                    {"name": name, "description": description, "parameters": parameters}});
                dumps(&spec, &mut self.text);
            }
            self.text.push(']');
            self.token(TOOLS + 1);
        }
        let effort = match field(body, "reasoning_effort") {
            None => "high",
            Some(v) => match v.as_str() {
                Some(e @ ("low" | "high" | "max")) => e,
                _ => return fail("reasoning_effort must be low, high or max"),
            },
        };
        let mut settings = Map::new();
        if let Some(format) = body.get("response_format") {
            if is(format, "type", "json_schema") {
                match format.get("json_schema").and_then(|s| s.get("schema")) {
                    None => return fail("Expected json_schema.schema in response_format"),
                    Some(Value::Null) => {}
                    Some(schema) => {
                        settings.insert("json_schema".into(), schema.clone());
                    }
                }
            } else if is(format, "type", "json_object") {
                settings.insert(
                    "json_schema".into(),
                    json!({"anyOf": [{"type": "object"}, {"type": "array"}]}),
                );
            }
        }
        settings.insert("reasoning_effort".into(), effort.into());
        self.token(SETTINGS);
        dumps(&Value::Object(settings), &mut self.text);
        self.token(SETTINGS + 1);
        Ok(())
    }

    fn call(&mut self, call: &Value) -> Res<()> {
        let function = call.get("function").unwrap_or(&Value::Null);
        let name = text(function.get("name"))?;
        self.token(CALLS);
        self.text += name;
        self.token(ARGS);
        match field(function, "arguments") {
            None => self.text += "{}",
            Some(Value::String(s)) => self.text += s,
            Some(v) => dumps(v, &mut self.text),
        }
        Ok(())
    }

    fn results(&mut self, calls: &[Value], results: &[&Value]) -> Res<()> {
        let mut emit = |result: &Value| -> Res<()> {
            self.token(RESULTS);
            self.content(result, "tool", &mut State::default(), false)?;
            self.token(RESULTS + 1);
            Ok(())
        };
        // In call order, then the results that belong to no call.
        for id in calls.iter().filter_map(|c| field(c, "id")) {
            for r in results
                .iter()
                .filter(|r| r.get("tool_call_id").is_some_and(|i| equal(i, id)))
            {
                emit(r)?;
            }
        }
        for r in results {
            let known = |id| {
                calls
                    .iter()
                    .any(|c| c.get("id").is_some_and(|i| equal(i, id)))
            };
            if !field(r, "tool_call_id").is_some_and(known) {
                emit(r)?;
            }
        }
        Ok(())
    }
}

/// Facts about consecutive messages of one role.
#[derive(Default)]
struct Run<'a> {
    images: usize,
    last_image: bool,
    image: &'a str,
    thinking: bool,
    strip: Option<usize>, // last message with text
}

fn scan<'a>(messages: &'a [Value], roles: &[&str], start: usize) -> Res<Run<'a>> {
    let mut run = Run::default();
    for (i, m) in messages.iter().enumerate().skip(start) {
        if roles[i] != roles[start] {
            break;
        }
        run.thinking |= field(m, "reasoning_content")
            .or(field(m, "reasoning"))
            .is_some();
        match m.get("content") {
            Some(Value::String(c)) => {
                let markers = if roles[i] == "user" {
                    c.matches(MEDIA).count()
                } else {
                    0
                };
                if markers > 0 {
                    run.images += markers;
                    run.image = &c[c.rfind(MEDIA).unwrap()..];
                    run.last_image = c.ends_with("__>");
                } else if !c.is_empty() {
                    run.last_image = false;
                    run.strip = Some(i);
                }
            }
            Some(Value::Array(parts)) => {
                for part in parts {
                    if is(part, "type", "text") && field(part, "text").is_some() {
                        run.last_image = false;
                        run.strip = Some(i);
                    } else if is(part, "type", "thinking") {
                        run.thinking = true;
                    }
                }
            }
            Some(Value::Object(_)) => {}
            c if truthy(c) => return fail("Expected text content"),
            _ => {}
        }
    }
    Ok(run)
}

fn render(body: &Value, messages: &[Value]) -> Res<Vec<Value>> {
    // Only these four roles can be rendered, so others need not be told apart.
    let roles: Vec<&str> = messages
        .iter()
        .map(|m| match m.get("role").and_then(Value::as_str) {
            Some("developer") => "system",
            Some(role) => role,
            None => "",
        })
        .collect();
    let mut p = Prompt::default();
    let mut state = State::default();
    let mut run = Run::default();
    let mut first_user = true;
    let mut calls: Vec<Value> = vec![];
    let mut results: Vec<&Value> = vec![];
    for (i, m) in messages.iter().enumerate() {
        let role = roles[i];
        let first = i == 0 || roles[i - 1] != role;
        let last = i + 1 == messages.len() || roles[i + 1] != role;
        if first || role == "system" {
            state.text = false;
        }
        if first && matches!(role, "user" | "assistant") {
            run = scan(messages, &roles, i)?;
            state.img_first = role == "user" && run.images == 1 && run.last_image;
        }
        match role {
            "system" => {
                p.token(SYSTEM);
                p.content(m, role, &mut state, false)?;
                p.token(SYSTEM + 1);
            }
            "user" => {
                if std::mem::take(&mut first_user) {
                    p.preamble(body)?;
                }
                if first {
                    p.token(INST);
                    if state.img_first {
                        p.text += run.image; // the only image, moved to the front
                    }
                }
                p.content(m, role, &mut state, false)?;
                if last {
                    p.token(INST + 1);
                }
            }
            "assistant" => {
                if let Some(r) = field(m, "reasoning_content").or(field(m, "reasoning")) {
                    p.token(THINK);
                    p.text += text(Some(r))?;
                    p.token(THINK + 1);
                    state.text = false;
                }
                p.content(m, role, &mut state, !run.thinking && run.strip == Some(i))?;
                if first {
                    calls.clear();
                }
                match field(m, "tool_calls") {
                    None => {}
                    Some(Value::Array(a)) => calls.extend(a.iter().cloned()),
                    Some(_) => return fail("Expected a list in tool_calls"),
                }
                if last {
                    for call in &calls {
                        p.call(call)?;
                    }
                    if field(m, "prefix").is_none() {
                        p.token(EOS);
                    }
                }
            }
            "tool" => {
                results.push(m);
                if last {
                    p.results(&calls, &results)?;
                    results.clear();
                    calls.clear();
                }
            }
            _ => return fail(format!("Unsupported role: {}", text(m.get("role"))?)),
        }
    }
    if !p.text.is_empty() {
        p.parts.push(Value::String(p.text));
    }
    Ok(p.parts)
}

/// int(value) modulo 2**63.
fn seed(v: Option<&Value>) -> Res<u64> {
    const M: i128 = 1 << 63;
    let n = match v {
        None => {
            let mut b = [0; 8];
            getrandom::fill(&mut b).map_err(|e| e.to_string())?;
            return Ok(u64::from_le_bytes(b) >> 1);
        }
        Some(Value::Bool(b)) => *b as i128,
        Some(Value::Number(n)) => match (n.as_i64(), n.as_u64()) {
            (Some(i), _) => i as i128,
            (_, Some(u)) => u as i128,
            _ => {
                // A float above 2**116 is a multiple of 2**63.
                let f = n.as_f64().unwrap_or(0.0).trunc();
                if f.abs() < 2f64.powi(116) {
                    f as i128
                } else {
                    0
                }
            }
        },
        Some(Value::String(s)) => {
            let s = s.trim();
            let digits = s.strip_prefix(['+', '-']).unwrap_or(s);
            let mut n = 0;
            let mut after_digit = false;
            for c in digits.chars() {
                match c.to_digit(10) {
                    Some(d) => n = (n * 10 + d as i128) % M,
                    None if c == '_' && after_digit => {}
                    None => return fail("Invalid seed"),
                }
                after_digit = c != '_';
            }
            if !after_digit || digits.len() - digits.matches('_').count() > 4300 {
                return fail("Invalid seed");
            }
            if s.starts_with('-') {
                -n
            } else {
                n
            }
        }
        Some(_) => return fail("Invalid seed"),
    };
    Ok(n.rem_euclid(M) as u64)
}

/// The worker's request: parts, limit, seed and sampling options.
/// `claude` selects the Anthropic Messages format.
pub fn request(body: &Value, claude: bool) -> Result<Value, String> {
    let converted;
    let body = if claude {
        converted = anthropic(body)?;
        &converted
    } else {
        body
    };
    let messages = match body.get("messages") {
        Some(Value::Array(a)) if !a.is_empty() && a.iter().all(Value::is_object) => a,
        _ => return fail("Expected messages"),
    };
    for m in messages {
        if let Some(Value::Array(parts)) = m.get("content") {
            if !parts
                .iter()
                .all(|c| is(c, "type", "text") || is(c, "type", "thinking"))
            {
                return fail("NemoChonk supports text only");
            }
        }
    }
    if reserved(body) {
        return fail("Reserved template character");
    }
    let parts = render(body, messages)?;

    // JSON booleans are integers in Python and pass through unchanged.
    let integer = |v: &Value| v.is_boolean() || v.is_i64() || v.is_u64();
    let number = |v: &Value| v.as_bool().map(|b| b as u8 as f64).or(v.as_f64());
    let limit = body
        .get("max_completion_tokens")
        .or(body.get("max_tokens"))
        .cloned()
        .unwrap_or(json!(65536));
    if !integer(&limit) || number(&limit) < Some(1.0) {
        return fail("Invalid max_tokens");
    }
    let limit = if number(&limit) > Some(65536.0) {
        json!(65536)
    } else {
        limit
    };
    let mut wire = Map::new();
    wire.insert("parts".into(), parts.into());
    wire.insert("limit".into(), limit);
    wire.insert("seed".into(), seed(body.get("seed"))?.into());
    for (key, default, cap) in [
        ("temperature", json!(1), 10.0),
        ("min_p", json!(0.005), 1.0),
        ("top_p", json!(1), 1.0),
        ("top_k", json!(0), 262144.0),
        ("repeat_penalty", json!(1), 100.0),
        ("repeat_last_n", json!(64), 65536.0),
    ] {
        let v = body.get(key).cloned().unwrap_or(default);
        if !number(&v).is_some_and(|x| (0.0..=cap).contains(&x)) {
            return fail(format!("Invalid {key}"));
        }
        if matches!(key, "top_k" | "repeat_last_n") && !integer(&v) {
            return fail(format!("Expected integer {key}"));
        }
        wire.insert(key.into(), v);
    }
    Ok(Value::Object(wire))
}

/// Anthropic Messages body to the OpenAI form.
fn anthropic(body: &Value) -> Res<Value> {
    let mut messages = vec![];
    if let Some(system) = field(body, "system") {
        messages.push(json!({"role": "system", "content": system}));
    }
    for m in list(item(body, "messages")?, "messages")? {
        let content = item(m, "content")?;
        if content.is_string() {
            messages.push(m.clone());
            continue;
        }
        let role = item(m, "role")?;
        let mut said = String::new();
        let mut thinking = None;
        let mut calls = vec![];
        for part in list(content, "content")? {
            match item(part, "type")?.as_str() {
                Some("tool_result") => {
                    messages.push(json!({"role": "tool",
                    "tool_call_id": item(part, "tool_use_id")?, "content": item(part, "content")?}))
                }
                Some("tool_use") => calls.push(json!({"id": item(part, "id")?, "type": "function",
                    "function": {"name": item(part, "name")?, "arguments": item(part, "input")?}})),
                Some("text") => said += text(Some(item(part, "text")?))?,
                Some("thinking") => thinking = Some(item(part, "thinking")?),
                _ => return fail("Unsupported content block"),
            }
        }
        if !said.is_empty() || !calls.is_empty() {
            let mut msg = Map::new();
            msg.insert("role".into(), role.clone());
            msg.insert("content".into(), said.into());
            if let Some(t) = thinking {
                msg.insert("reasoning_content".into(), t.clone());
            }
            if !calls.is_empty() {
                msg.insert("tool_calls".into(), calls.into());
            }
            messages.push(Value::Object(msg));
        }
    }
    let mut tools = vec![];
    if let Some(given) = body.get("tools") {
        for t in list(given, "tools")? {
            tools.push(json!({"type": "function", "function": {
                "name": item(t, "name")?,
                "description": t.get("description").cloned().unwrap_or(json!("")),
                "parameters": item(t, "input_schema")?}}));
        }
    }
    let mut body = body.clone();
    let stop = body.get("stop_sequences").cloned().unwrap_or(Value::Null);
    body["messages"] = messages.into();
    body["tools"] = tools.into();
    body["stop"] = stop;
    Ok(body)
}
