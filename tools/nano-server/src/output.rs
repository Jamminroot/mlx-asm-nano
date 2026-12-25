use serde_json::{json, Map, Value};
use std::time::{SystemTime, UNIX_EPOCH};

const HEX: &[u8; 16] = b"0123456789abcdef";

fn random_hex(bytes: usize, take_chars: usize) -> Result<String, String> {
    let mut buf = [0u8; 16];
    debug_assert!(bytes <= buf.len() && take_chars <= bytes * 2);
    getrandom::fill(&mut buf[..bytes]).map_err(|_| "Random source failed".to_string())?;
    let mut out = String::with_capacity(take_chars);
    for &b in &buf[..bytes] {
        if out.len() < take_chars {
            out.push(HEX[(b >> 4) as usize] as char);
        }
        if out.len() < take_chars {
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
    }
    Ok(out)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Field {
    Content,
    Reasoning,
    Name,
    Args,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BlockKind {
    Text,
    Thinking,
}

impl BlockKind {
    fn as_str(self) -> &'static str {
        match self {
            BlockKind::Text => "text",
            BlockKind::Thinking => "thinking",
        }
    }
    fn delta_type(self) -> &'static str {
        match self {
            BlockKind::Text => "text_delta",
            BlockKind::Thinking => "thinking_delta",
        }
    }
}

/// Incremental UTF-8 decoder matching Python's `codecs.getincrementaldecoder('utf-8')('replace')`.
#[derive(Default)]
struct Utf8Decoder {
    buf: Vec<u8>,
}

impl Utf8Decoder {
    fn decode(&mut self, input: &[u8]) -> String {
        if input.is_empty() && self.buf.is_empty() {
            return String::new();
        }
        self.buf.extend_from_slice(input);
        let mut out = String::with_capacity(self.buf.len());
        let mut offset = 0usize;
        while offset < self.buf.len() {
            match std::str::from_utf8(&self.buf[offset..]) {
                Ok(valid) => {
                    out.push_str(valid);
                    offset = self.buf.len();
                }
                Err(err) => {
                    let valid_len = err.valid_up_to();
                    if valid_len > 0 {
                        // SAFETY: guaranteed valid UTF-8 by `from_utf8`.
                        let s = unsafe {
                            std::str::from_utf8_unchecked(&self.buf[offset..offset + valid_len])
                        };
                        out.push_str(s);
                        offset += valid_len;
                    }
                    match err.error_len() {
                        Some(bad_len) => {
                            out.push('\u{FFFD}');
                            offset += bad_len;
                        }
                        None => {
                            // Incomplete multi-byte sequence at end; keep for next token.
                            break;
                        }
                    }
                }
            }
        }
        if offset > 0 {
            self.buf.drain(..offset);
        }
        out
    }
}

fn parse_stops(body: &Value, claude: bool) -> Result<Vec<String>, String> {
    let key = if claude { "stop_sequences" } else { "stop" };
    match body.get(key) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => {
            if s.is_empty() {
                Ok(Vec::new())
            } else {
                Ok(vec![s.clone()])
            }
        }
        Some(Value::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                match item.as_str() {
                    Some(s) if !s.is_empty() => out.push(s.to_owned()),
                    _ => return Err("Invalid stop sequences".to_string()),
                }
            }
            Ok(out)
        }
        Some(_) => Err("Invalid stop sequences".to_string()),
    }
}

pub struct Output {
    stream: bool,
    claude: bool,
    id: String,
    created: u64,
    model: String,
    prompt: u64,
    cached: u64,
    stops: Vec<String>,
    max_stop_chars: usize,
    msg: Map<String, Value>,
    blocks: Vec<Value>,
    open_kind: Option<BlockKind>,
    utf8: Utf8Decoder,
    field: Field,
    n: u64,
    name: String,
    args: String,
    pending: String,
    stopped: bool,
    out_buf: Vec<u8>,
}

impl Output {
    #[cfg(test)]
    pub fn new(body: &Value, claude: bool, meta: &Value) -> Result<Self, String> {
        let mut out = Self::prepare(body, claude)?;
        out.set_meta(
            meta["prompt"].as_u64().unwrap_or_default(),
            meta["cached"].as_u64().unwrap_or_default(),
        );
        Ok(out)
    }

    pub fn set_meta(&mut self, prompt: u64, cached: u64) {
        self.prompt = prompt;
        self.cached = cached;
    }

    pub fn prepare(body: &Value, claude: bool) -> Result<Self, String> {
        let model = body
            .get("model")
            .and_then(Value::as_str)
            .ok_or_else(|| "Missing model".to_string())?
            .to_owned();
        let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
        let stops = parse_stops(body, claude)?;
        let max_stop_chars = stops.iter().map(|s| s.chars().count()).max().unwrap_or(0);
        let id = format!("chatcmpl-{}", random_hex(10, 20)?);
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();

        let mut msg = Map::new();
        msg.insert("role".to_string(), Value::String("assistant".to_string()));
        msg.insert("content".to_string(), Value::String(String::new()));

        Ok(Self {
            stream,
            claude,
            id,
            created,
            model,
            prompt: 0,
            cached: 0,
            stops,
            max_stop_chars,
            msg,
            blocks: Vec::new(),
            open_kind: None,
            utf8: Utf8Decoder::default(),
            field: Field::Content,
            n: 0,
            name: String::new(),
            args: String::new(),
            pending: String::new(),
            stopped: false,
            out_buf: Vec::new(),
        })
    }

    pub fn start(&mut self) -> Vec<u8> {
        if !self.stream {
            return Vec::new();
        }
        if self.claude {
            let msg = self.anthropic_message(None, 0);
            let mut obj = Map::new();
            obj.insert("message".to_string(), msg);
            self.push_event(Some("message_start"), obj);
        } else {
            let mut delta = Map::new();
            delta.insert("role".to_string(), Value::String("assistant".to_string()));
            self.push_delta(None, delta);
        }
        self.take_buf()
    }

    pub fn token(&mut self, id: u32, bytes: &[u8]) -> (Vec<u8>, bool) {
        if self.stopped {
            return (Vec::new(), false);
        }
        self.n += 1;

        if matches!(id, 34 | 35 | 9 | 32) {
            if id == 9 && self.field == Field::Args {
                self.emit_tool();
            }
            if !self.pending.is_empty() {
                let p = std::mem::take(&mut self.pending);
                self.emit_text(self.field, &p);
            }
            self.field = match id {
                34 => Field::Reasoning,
                35 => Field::Content,
                9 => Field::Name,
                32 => Field::Args,
                _ => unreachable!(),
            };
            if id == 9 {
                self.name.clear();
                self.args.clear();
            }
            return (self.take_buf(), false);
        }

        let text = self.utf8.decode(bytes);
        match self.field {
            Field::Name => self.name.push_str(&text),
            Field::Args => self.args.push_str(&text),
            Field::Content if !self.stops.is_empty() => {
                self.pending.push_str(&text);
                if let Some(pos) = self
                    .stops
                    .iter()
                    .filter_map(|s| self.pending.find(s.as_str()))
                    .min()
                {
                    let prefix = self.pending[..pos].to_owned();
                    self.pending.clear();
                    self.emit_text(Field::Content, &prefix);
                    self.stopped = true;
                    return (self.take_buf(), true);
                }
                let keep = self.max_stop_chars.saturating_sub(1);
                let char_len = self.pending.chars().count();
                if char_len > keep {
                    if keep == 0 {
                        let flush = std::mem::take(&mut self.pending);
                        self.emit_text(Field::Content, &flush);
                    } else if let Some((split, _)) =
                        self.pending.char_indices().nth(char_len - keep)
                    {
                        let flush = self.pending[..split].to_owned();
                        self.pending.drain(..split);
                        self.emit_text(Field::Content, &flush);
                    }
                }
            }
            Field::Content | Field::Reasoning => self.emit_text(self.field, &text),
        }

        (self.take_buf(), false)
    }

    pub fn finish(&mut self, reason: &str, timings: Value) -> Vec<u8> {
        if !self.pending.is_empty() {
            let p = std::mem::take(&mut self.pending);
            self.emit_text(self.field, &p);
        }
        if self.field == Field::Args && reason != "length" {
            self.emit_tool();
            self.field = Field::Content;
            self.name.clear();
            self.args.clear();
        }

        let has_tools = self
            .msg
            .get("tool_calls")
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty());
        let final_reason = if has_tools && reason != "length" {
            "tool_calls"
        } else {
            reason
        };

        if self.claude {
            self.close_block();
            let stop = match final_reason {
                "length" => "max_tokens",
                "tool_calls" => "tool_use",
                "stop" => "end_turn",
                other => other,
            };
            if !self.stream {
                self.out_buf.clear();
                return serde_json::to_vec(&self.anthropic_message(Some(stop), self.n))
                    .unwrap_or_default();
            }
            let mut obj = Map::new();
            obj.insert(
                "delta".to_string(),
                json!({"stop_reason": stop, "stop_sequence": Value::Null}),
            );
            obj.insert("usage".to_string(), json!({"output_tokens": self.n}));
            self.push_event(Some("message_delta"), obj);
            self.push_event(Some("message_stop"), Map::new());
            return self.take_buf();
        }

        let usage = json!({
            "prompt_tokens": self.prompt,
            "completion_tokens": self.n,
            "total_tokens": self.prompt + self.n,
            "prompt_tokens_details": { "cached_tokens": self.cached }
        });

        if self.stream {
            let mut obj = self.openai_base();
            obj.insert(
                "object".to_string(),
                Value::String("chat.completion.chunk".to_string()),
            );
            obj.insert("usage".to_string(), usage);
            obj.insert("timings".to_string(), timings);
            obj.insert(
                "choices".to_string(),
                json!([{"index": 0, "delta": {}, "finish_reason": final_reason}]),
            );
            self.push_event(None, obj);
            self.out_buf.extend_from_slice(b"data: [DONE]\n\n");
            self.take_buf()
        } else {
            self.out_buf.clear();
            let mut obj = self.openai_base();
            obj.insert(
                "object".to_string(),
                Value::String("chat.completion".to_string()),
            );
            obj.insert("usage".to_string(), usage);
            obj.insert("timings".to_string(), timings);
            obj.insert(
                "choices".to_string(),
                json!([{"index": 0, "message": Value::Object(self.msg.clone()), "finish_reason": final_reason}]),
            );
            serde_json::to_vec(&Value::Object(obj)).unwrap_or_default()
        }
    }

    fn take_buf(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.out_buf)
    }

    fn openai_base(&self) -> Map<String, Value> {
        let mut obj = Map::new();
        obj.insert("id".to_string(), Value::String(self.id.clone()));
        obj.insert("created".to_string(), Value::from(self.created));
        obj.insert("model".to_string(), Value::String(self.model.clone()));
        obj
    }

    fn anthropic_message(&self, reason: Option<&str>, n: u64) -> Value {
        let mut obj = Map::new();
        obj.insert("id".to_string(), Value::String(self.id.clone()));
        obj.insert("model".to_string(), Value::String(self.model.clone()));
        obj.insert("role".to_string(), Value::String("assistant".to_string()));
        obj.insert("type".to_string(), Value::String("message".to_string()));
        obj.insert("content".to_string(), Value::Array(self.blocks.clone()));
        obj.insert(
            "stop_reason".to_string(),
            match reason {
                Some(r) => Value::String(r.to_string()),
                None => Value::Null,
            },
        );
        obj.insert("stop_sequence".to_string(), Value::Null);
        obj.insert(
            "usage".to_string(),
            json!({"input_tokens": self.prompt, "output_tokens": n}),
        );
        Value::Object(obj)
    }

    fn push_event(&mut self, kind: Option<&str>, mut obj: Map<String, Value>) {
        if let Some(k) = kind {
            obj.insert("type".to_string(), Value::String(k.to_string()));
            self.out_buf.extend_from_slice(b"event: ");
            self.out_buf.extend_from_slice(k.as_bytes());
            self.out_buf.push(b'\n');
        }
        self.out_buf.extend_from_slice(b"data: ");
        let _ = serde_json::to_writer(&mut self.out_buf, &Value::Object(obj));
        self.out_buf.extend_from_slice(b"\n\n");
    }

    fn push_delta(&mut self, finish: Option<&str>, fields: Map<String, Value>) {
        let mut obj = self.openai_base();
        obj.insert(
            "object".to_string(),
            Value::String("chat.completion.chunk".to_string()),
        );
        let mut choice = Map::new();
        choice.insert("index".to_string(), Value::from(0u64));
        choice.insert("delta".to_string(), Value::Object(fields));
        choice.insert(
            "finish_reason".to_string(),
            match finish {
                Some(r) => Value::String(r.to_string()),
                None => Value::Null,
            },
        );
        obj.insert(
            "choices".to_string(),
            Value::Array(vec![Value::Object(choice)]),
        );
        self.push_event(None, obj);
    }

    fn close_block(&mut self) {
        if self.open_kind.is_some() && self.stream {
            let mut obj = Map::new();
            obj.insert(
                "index".to_string(),
                Value::from(self.blocks.len().saturating_sub(1) as u64),
            );
            self.push_event(Some("content_block_stop"), obj);
        }
        self.open_kind = None;
    }

    fn emit_text(&mut self, field: Field, piece: &str) {
        if piece.is_empty() {
            return;
        }
        let field_name = match field {
            Field::Content => "content",
            Field::Reasoning => "reasoning_content",
            Field::Name | Field::Args => return,
        };
        match self.msg.get_mut(field_name) {
            Some(Value::String(s)) => s.push_str(piece),
            _ => {
                self.msg
                    .insert(field_name.to_string(), Value::String(piece.to_owned()));
            }
        }

        if !self.claude {
            if self.stream {
                let mut fields = Map::new();
                fields.insert(field_name.to_string(), Value::String(piece.to_owned()));
                self.push_delta(None, fields);
            }
            return;
        }

        let kind = if field == Field::Content {
            BlockKind::Text
        } else {
            BlockKind::Thinking
        };
        let kstr = kind.as_str();
        if self.open_kind != Some(kind) {
            self.close_block();
            self.open_kind = Some(kind);
            let mut blk = Map::new();
            blk.insert("type".to_string(), Value::String(kstr.to_string()));
            blk.insert(kstr.to_string(), Value::String(String::new()));
            let blk_val = Value::Object(blk);
            let idx = self.blocks.len();
            self.blocks.push(blk_val.clone());
            if self.stream {
                let mut obj = Map::new();
                obj.insert("index".to_string(), Value::from(idx as u64));
                obj.insert("content_block".to_string(), blk_val);
                self.push_event(Some("content_block_start"), obj);
            }
        }
        let idx = self.blocks.len() - 1;
        if let Some(Value::String(s)) = self.blocks[idx].get_mut(kstr) {
            s.push_str(piece);
        }
        if self.stream {
            let mut delta = Map::new();
            delta.insert(
                "type".to_string(),
                Value::String(kind.delta_type().to_string()),
            );
            delta.insert(kstr.to_string(), Value::String(piece.to_owned()));
            let mut obj = Map::new();
            obj.insert("index".to_string(), Value::from(idx as u64));
            obj.insert("delta".to_string(), Value::Object(delta));
            self.push_event(Some("content_block_delta"), obj);
        }
    }

    fn emit_tool(&mut self) {
        let name = self.name.clone();
        let args = self.args.clone();
        let parsed: Value = match serde_json::from_str(&args) {
            Ok(v) => v,
            Err(_) => {
                let fallback = format!("[TOOL_CALLS]{name}[ARGS]{args}");
                self.emit_text(Field::Content, &fallback);
                return;
            }
        };

        let call_id = random_hex(5, 9).unwrap_or_else(|_| "000000000".to_string());
        let mut func = Map::new();
        func.insert("name".to_string(), Value::String(name.clone()));
        func.insert("arguments".to_string(), Value::String(args.clone()));

        let mut call_map = Map::new();
        call_map.insert("id".to_string(), Value::String(call_id.clone()));
        call_map.insert("type".to_string(), Value::String("function".to_string()));
        call_map.insert("function".to_string(), Value::Object(func));
        let call_val = Value::Object(call_map.clone());

        let call_index = self
            .msg
            .get("tool_calls")
            .and_then(Value::as_array)
            .map_or(0, Vec::len);

        if self.claude {
            self.close_block();
            let index = self.blocks.len();
            let mut blk = Map::new();
            blk.insert("type".to_string(), Value::String("tool_use".to_string()));
            blk.insert("name".to_string(), Value::String(name));
            blk.insert("id".to_string(), Value::String(call_id));
            blk.insert("input".to_string(), Value::Object(Map::new()));
            let start_blk = Value::Object(blk.clone());
            if self.stream {
                let mut start_ev = Map::new();
                start_ev.insert("index".to_string(), Value::from(index as u64));
                start_ev.insert("content_block".to_string(), start_blk);
                self.push_event(Some("content_block_start"), start_ev);

                let mut delta = Map::new();
                delta.insert(
                    "type".to_string(),
                    Value::String("input_json_delta".to_string()),
                );
                delta.insert("partial_json".to_string(), Value::String(args));
                let mut delta_ev = Map::new();
                delta_ev.insert("index".to_string(), Value::from(index as u64));
                delta_ev.insert("delta".to_string(), Value::Object(delta));
                self.push_event(Some("content_block_delta"), delta_ev);

                let mut stop_ev = Map::new();
                stop_ev.insert("index".to_string(), Value::from(index as u64));
                self.push_event(Some("content_block_stop"), stop_ev);
            }
            blk.insert("input".to_string(), parsed);
            self.blocks.push(Value::Object(blk));
        } else if self.stream {
            let mut chunk_call = call_map;
            chunk_call.insert("index".to_string(), Value::from(call_index as u64));
            let mut fields = Map::new();
            fields.insert(
                "tool_calls".to_string(),
                Value::Array(vec![Value::Object(chunk_call)]),
            );
            self.push_delta(None, fields);
        }

        match self.msg.get_mut("tool_calls") {
            Some(Value::Array(arr)) => arr.push(call_val),
            _ => {
                self.msg
                    .insert("tool_calls".to_string(), Value::Array(vec![call_val]));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::process::Command;

    #[derive(Debug, PartialEq)]
    enum Frame {
        Sse { event: Option<String>, data: Value },
        Done,
    }

    fn parse_sse(raw: &[u8]) -> Vec<Frame> {
        let s = std::str::from_utf8(raw).expect("valid UTF-8 SSE");
        if s.is_empty() {
            return Vec::new();
        }
        assert!(s.ends_with("\n\n"), "SSE must end with blank line: {s:?}");
        let mut frames = Vec::new();
        for block in s[..s.len() - 2].split("\n\n") {
            let mut ev = None;
            let mut data_str = None;
            for line in block.split('\n') {
                if let Some(rest) = line.strip_prefix("event: ") {
                    ev = Some(rest.to_string());
                } else if let Some(rest) = line.strip_prefix("data: ") {
                    data_str = Some(rest);
                } else {
                    panic!("unexpected SSE line: {line:?}");
                }
            }
            let d = data_str.expect("SSE block missing data:");
            if d == "[DONE]" {
                assert!(ev.is_none());
                frames.push(Frame::Done);
            } else {
                let val: Value = serde_json::from_str(d).expect("valid SSE JSON");
                frames.push(Frame::Sse {
                    event: ev,
                    data: val,
                });
            }
        }
        frames
    }

    fn is_hex(s: &str, len: usize) -> bool {
        s.len() == len && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    }

    fn normalize(v: &mut Value) {
        match v {
            Value::Object(map) => {
                for (k, val) in map.iter_mut() {
                    if k == "id" {
                        if let Some(s) = val.as_str() {
                            if let Some(hex) = s.strip_prefix("chatcmpl-") {
                                assert!(is_hex(hex, 20), "bad chatcmpl id: {s}");
                                *val = Value::String("chatcmpl-<ID>".to_string());
                                continue;
                            }
                            if is_hex(s, 9) {
                                *val = Value::String("<CALLID>".to_string());
                                continue;
                            }
                        }
                    }
                    if k == "created" && val.is_u64() {
                        assert!(val.as_u64().unwrap() > 1_700_000_000);
                        *val = Value::from(0u64);
                        continue;
                    }
                    normalize(val);
                }
            }
            Value::Array(arr) => {
                for item in arr.iter_mut() {
                    normalize(item);
                }
            }
            _ => {}
        }
    }

    fn normalize_frames(frames: &mut [Frame]) {
        for f in frames {
            if let Frame::Sse { data, .. } = f {
                normalize(data);
            }
        }
    }

    fn run_rust(
        body: &Value,
        claude: bool,
        meta: &Value,
        tokens: &[(u32, &[u8])],
        reason: &str,
        timings: Value,
    ) -> (Vec<u8>, Vec<bool>) {
        let mut out = Output::new(body, claude, meta).expect("Output::new");
        let mut buf = out.start();
        let mut stops = Vec::new();
        for &(id, bytes) in tokens {
            let (chunk, stop) = out.token(id, bytes);
            buf.extend_from_slice(&chunk);
            stops.push(stop);
        }
        buf.extend_from_slice(&out.finish(reason, timings));
        (buf, stops)
    }

    #[test]
    fn test_utf8_incremental_matches_whatwg_and_python() {
        let cases: &[(&[&[u8]], &[&str])] = &[
            (&[b"\x80"], &["\u{FFFD}"]),
            (&[b"\xc0\xaf"], &["\u{FFFD}\u{FFFD}"]),
            (&[b"\xc2", b"\xa2"], &["", "\u{00A2}"]),
            (&[b"\xc2", b"A"], &["", "\u{FFFD}A"]),
            (&[b"\xe0\xa0", b"\x80"], &["", "\u{0800}"]),
            (&[b"\xe0\x80\x80"], &["\u{FFFD}\u{FFFD}\u{FFFD}"]),
            (&[b"\xed\xa0\x80"], &["\u{FFFD}\u{FFFD}\u{FFFD}"]),
            (&[b"\xf0\x9f", b"\x9a\x80"], &["", "\u{1F680}"]),
            (&[b"\xf0\x9f", b"X"], &["", "\u{FFFD}X"]),
            (
                &[b"\xf4\x90\x80\x80"],
                &["\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}"],
            ),
            (
                &[b"\xf5\x80\x80\x80"],
                &["\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}"],
            ),
            (&[b"a\xe2", b"\x82", b"\xac!"], &["a", "", "\u{20AC}!"]),
            (&[b"\xe2\x82"], &[""]),
            // Cyrillic split across 3 tokens: "Привет"
            (
                &[
                    &[0xD0],
                    &[0x9F, 0xD1, 0x80, 0xD0],
                    &[0xB8, 0xD0, 0xB2, 0xD0, 0xB5, 0xD1, 0x82],
                ],
                &["", "Пр", "ивет"],
            ),
        ];
        for (chunks, expected) in cases {
            let mut dec = Utf8Decoder::default();
            let got: Vec<String> = chunks.iter().map(|c| dec.decode(c)).collect();
            let exp: Vec<String> = expected.iter().map(|s| (*s).to_string()).collect();
            assert_eq!(got, exp, "chunks={chunks:?}");
        }
    }

    #[test]
    fn test_validation_errors() {
        let meta = json!({"prompt": 10, "cached": 2});
        assert!(Output::new(&json!({}), false, &meta).is_err());
        assert!(Output::new(&json!({"model": 123}), false, &meta).is_err());
        assert!(Output::new(&json!({"model": "m", "stop": [""]}), false, &meta).is_err());
        assert!(Output::new(&json!({"model": "m", "stop": [123]}), false, &meta).is_err());
        assert!(Output::new(&json!({"model": "m", "stop": 42}), false, &meta).is_err());
        assert!(Output::new(&json!({"model": "m", "stop_sequences": [""]}), true, &meta).is_err());
        // Valid empty/null/string stop values
        assert!(Output::new(&json!({"model": "m", "stop": null}), false, &meta).is_ok());
        assert!(Output::new(&json!({"model": "m", "stop": ""}), false, &meta).is_ok());
        assert!(Output::new(&json!({"model": "m", "stop": []}), false, &meta).is_ok());
        assert!(Output::new(&json!({"model": "m", "stop": "END"}), false, &meta).is_ok());
        assert!(Output::new(
            &json!({"model": "m", "stop_sequences": ["END"]}),
            true,
            &meta
        )
        .is_ok());
    }

    #[test]
    fn test_stop_sequences_multibyte_and_sigusr1_once() {
        let meta = json!({"prompt": 12, "cached": 4});
        let body = json!({"model": "nano", "stream": true, "stop": ["СТОП", "END"]});
        let timings =
            json!({"prompt_per_second": 100.0, "predicted_per_second": 50.0, "cache_n": 4});
        let tokens: Vec<(u32, &[u8])> = vec![
            (100, "При".as_bytes()),
            (101, "вет ".as_bytes()),
            (102, "СТ".as_bytes()),
            (103, "ОП!".as_bytes()),
            // Trailing tokens after stop MUST be ignored and NEVER return true again.
            (104, "ignored".as_bytes()),
            (105, "still ignored".as_bytes()),
        ];
        let (raw, stops) = run_rust(&body, false, &meta, &tokens, "stop", timings);
        assert_eq!(stops, vec![false, false, false, true, false, false]);
        let frames = parse_sse(&raw);
        let mut text = String::new();
        for f in &frames {
            if let Frame::Sse { data, .. } = f {
                if let Some(c) = data["choices"][0]["delta"]["content"].as_str() {
                    text.push_str(c);
                }
            }
        }
        assert_eq!(text, "Привет ");
        // completion_tokens == 4 (only tokens up to and including the triggering token)
        let last_sse = match &frames[frames.len() - 2] {
            Frame::Sse { data, .. } => data,
            _ => panic!("expected final chunk before [DONE]"),
        };
        assert_eq!(last_sse["usage"]["completion_tokens"], 4);
        assert_eq!(frames.last(), Some(&Frame::Done));
    }

    #[test]
    fn test_single_char_stop_and_earliest_overlap() {
        let meta = json!({"prompt": 5, "cached": 0});
        let body = json!({"model": "nano", "stream": false, "stop": ["bc", "ab"]});
        let tokens: Vec<(u32, &[u8])> = vec![(10, b"x"), (11, b"abc")];
        let (raw, stops) = run_rust(&body, false, &meta, &tokens, "stop", json!({}));
        assert_eq!(stops, vec![false, true]);
        let v: Value = serde_json::from_slice(&raw).unwrap();
        assert_eq!(v["choices"][0]["message"]["content"], "x");

        // 1-char stop (keep == 0): emits immediately without holding back
        let body1 = json!({"model": "nano", "stream": true, "stop": ["!"]});
        let mut out = Output::new(&body1, false, &meta).unwrap();
        let _ = out.start();
        let (c1, s1) = out.token(10, b"hi");
        assert!(!s1 && !c1.is_empty());
        let (c2, s2) = out.token(11, b" ok!");
        assert!(s2);
        let f2 = parse_sse(&c2);
        assert_eq!(f2.len(), 1);
        if let Frame::Sse { data, .. } = &f2[0] {
            assert_eq!(data["choices"][0]["delta"]["content"], " ok");
        }
    }

    #[test]
    fn test_tools_valid_invalid_and_length_truncated() {
        let meta = json!({"prompt": 20, "cached": 5});
        let timings = json!({"cache_n": 5});

        // 1. Multiple tool calls + invalid JSON fallback + valid JSON
        let tokens: Vec<(u32, &[u8])> = vec![
            (34, b""),
            (100, b"think"),
            (35, b""),
            (101, b"hi "),
            (9, b""),
            (102, b"bad_tool"),
            (32, b""),
            (103, b"{not json"),
            (9, b""),
            (104, b"good_tool"),
            (32, b""),
            (105, b"{\"b\":2,\"a\":1}"),
        ];
        // OpenAI non-stream
        let (raw, _) = run_rust(
            &json!({"model": "nano", "stream": false}),
            false,
            &meta,
            &tokens,
            "stop",
            timings.clone(),
        );
        let v: Value = serde_json::from_slice(&raw).unwrap();
        assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(v["choices"][0]["message"]["reasoning_content"], "think");
        assert_eq!(
            v["choices"][0]["message"]["content"],
            "hi [TOOL_CALLS]bad_tool[ARGS]{not json"
        );
        let calls = v["choices"][0]["message"]["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "good_tool");
        assert_eq!(calls[0]["function"]["arguments"], "{\"b\":2,\"a\":1}");

        // 2. Truncated tool args with reason == "length": MUST NOT emit tool call
        let trunc_tokens: Vec<(u32, &[u8])> = vec![
            (9, b""),
            (104, b"good_tool"),
            (32, b""),
            (105, b"{\"a\":1}"),
        ];
        let (raw_len, _) = run_rust(
            &json!({"model": "nano", "stream": false}),
            true,
            &meta,
            &trunc_tokens,
            "length",
            timings,
        );
        let vl: Value = serde_json::from_slice(&raw_len).unwrap();
        assert_eq!(vl["stop_reason"], "max_tokens");
        assert_eq!(vl["content"], json!([]));
    }

    #[test]
    fn test_differential_against_python_nano_api() {
        let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        let py_file = repo_root.join("tools/nano_api.py");
        assert!(py_file.is_file(), "missing {}", py_file.display());

        let py_driver = r#"
import base64, codecs, importlib.util, io, json, sys, types

try:
    import jinja2  # noqa: F401
except ModuleNotFoundError:
    stub = types.ModuleType("jinja2")
    class _Env:
        def __init__(self): self.filters = {}
        def from_string(self, s): return s
    class _Err(Exception): pass
    stub.Environment = _Env
    stub.TemplateError = _Err
    sys.modules["jinja2"] = stub

spec = importlib.util.spec_from_file_location("nano_api", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

class FakeHandler:
    def __init__(self):
        self.wfile = io.BytesIO()
        self.reply_body = None
    def send_response(self, code): pass
    def send_header(self, k, v): pass
    def end_headers(self): pass
    def reply(self, code, obj):
        self.reply_body = json.dumps(obj, ensure_ascii=False).encode()

cases = json.loads(sys.stdin.read())
results = []
for c in cases:
    body = dict(c["body"])
    claude = c["claude"]
    if claude:
        body = dict(body, stop=body.get("stop_sequences"))
    stops = body.get("stop") or []
    if isinstance(stops, str): stops = [stops]
    h = FakeHandler()
    out = mod.Output(h, body, claude, c["meta"])
    dec = codecs.getincrementaldecoder("utf-8")("replace")
    field = "content"
    n = 0
    name = args = pending = ""
    stopped = False
    stop_flags = []
    for tok in c["tokens"]:
        if stopped:
            stop_flags.append(False)
            continue
        n += 1
        tid = tok["id"]
        if tid in (34, 35, 9, 32):
            if tid == 9 and field == "args":
                out.tool(name, args)
            if pending:
                out.text(field, pending)
            pending = ""
            field = {34: "reasoning_content", 35: "content", 9: "name", 32: "args"}[tid]
            if tid == 9:
                name = args = ""
            stop_flags.append(False)
            continue
        text = dec.decode(bytes(tok["bytes"]))
        fired = False
        if field == "name":
            name += text
        elif field == "args":
            args += text
        elif stops and field == "content":
            pending += text
            pos = min((pending.index(s) for s in stops if s in pending), default=-1)
            if pos >= 0:
                out.text(field, pending[:pos])
                pending = ""
                stopped = True
                fired = True
            else:
                keep = max(map(len, stops)) - 1
                if len(pending) > keep:
                    out.text(field, pending[:len(pending)-keep])
                    pending = pending[len(pending)-keep:]
        else:
            out.text(field, text)
        stop_flags.append(fired)
    if pending:
        out.text(field, pending)
    if field == "args" and c["reason"] != "length":
        out.tool(name, args)
    out.finish(c["reason"], n, c["timings"])
    raw = h.wfile.getvalue() if body.get("stream", False) else h.reply_body
    results.append({"raw_b64": base64.b64encode(raw).decode(), "stops": stop_flags})
print(json.dumps(results))
"#;

        let meta = json!({"prompt": 42, "cached": 17});
        let timings =
            json!({"prompt_per_second": 123.5, "predicted_per_second": 64.25, "cache_n": 17});

        // Build diverse scenarios spanning OpenAI/Anthropic x stream/non-stream x UTF-8/stops/thinking/tools/length
        type Scenario<'a> = (Value, bool, Vec<(u32, Vec<u8>)>, &'a str);
        let scenarios: Vec<Scenario<'_>> = vec![
            // 1. OpenAI stream: thinking + split UTF-8 + ill-formed bytes + content
            (
                json!({"model": "nemochonk-nano-95b-a7b", "stream": true}),
                false,
                vec![
                    (34, vec![]),
                    (10, b"step ".to_vec()),
                    (11, vec![0xF0, 0x9F]),
                    (12, vec![0x9A, 0x80]),
                    (35, vec![]),
                    (13, vec![0xD0]),
                    (14, vec![0x9F, 0xD1, 0x80, 0x80]),
                    (15, b"ok".to_vec()),
                ],
                "stop",
            ),
            // 2. OpenAI non-stream: thinking + content + multiple tools + bad tool fallback
            (
                json!({"model": "nemochonk-nano-95b-a7b", "stream": false}),
                false,
                vec![
                    (34, vec![]),
                    (10, b"plan".to_vec()),
                    (35, vec![]),
                    (11, b"call:".to_vec()),
                    (9, vec![]),
                    (12, b"t1".to_vec()),
                    (32, vec![]),
                    (13, b"{\"k\":1,\"z\":[2,3]}".to_vec()),
                    (9, vec![]),
                    (14, b"broken".to_vec()),
                    (32, vec![]),
                    (15, b"{bad".to_vec()),
                    (9, vec![]),
                    (16, b"t2".to_vec()),
                    (32, vec![]),
                    (17, b"{}".to_vec()),
                ],
                "stop",
            ),
            // 3. Anthropic stream: thinking -> text -> tool_use -> text (invalid tool) -> tool_use
            (
                json!({"model": "claude-nano", "stream": true}),
                true,
                vec![
                    (34, vec![]),
                    (10, b"hmm".to_vec()),
                    (35, vec![]),
                    (11, "Привет ".as_bytes().to_vec()),
                    (9, vec![]),
                    (12, b"search".to_vec()),
                    (32, vec![]),
                    (13, "{\"q\":\"тест\"}".as_bytes().to_vec()),
                    (9, vec![]),
                    (14, b"oops".to_vec()),
                    (32, vec![]),
                    (15, b"invalid".to_vec()),
                    (9, vec![]),
                    (16, b"done".to_vec()),
                    (32, vec![]),
                    (17, b"{\"ok\":true}".to_vec()),
                ],
                "stop",
            ),
            // 4. Anthropic non-stream with stop_sequences split across tokens + UTF-8
            (
                json!({"model": "claude-nano", "stream": false, "stop_sequences": ["КОНЕЦ", "###"]}),
                true,
                vec![
                    (34, vec![]),
                    (10, "КОНЕЦ in thinking must NOT stop".as_bytes().to_vec()),
                    (35, vec![]),
                    (11, "Ответ: ".as_bytes().to_vec()),
                    (12, "КО".as_bytes().to_vec()),
                    (13, "НЕЦ tail".as_bytes().to_vec()),
                    (14, b"ignored".to_vec()),
                ],
                "stop",
            ),
            // 5. OpenAI stream with stop sequence NOT matched -> pending flushed at control token & finish
            (
                json!({"model": "nemochonk-nano-95b-a7b", "stream": true, "stop": "STOP!"}),
                false,
                vec![
                    (10, b"hello STO".to_vec()),
                    (34, vec![]),
                    (11, b"more think".to_vec()),
                    (35, vec![]),
                    (12, b"tail ST".to_vec()),
                ],
                "stop",
            ),
            // 6. Anthropic stream with reason == "length" and truncated tool call
            (
                json!({"model": "claude-nano", "stream": true}),
                true,
                vec![
                    (10, b"partial ".to_vec()),
                    (9, vec![]),
                    (11, b"fn".to_vec()),
                    (32, vec![]),
                    (12, b"{\"x\":1}".to_vec()),
                ],
                "length",
            ),
            // 7. OpenAI stream with tool call ALREADY completed, then reason == "length"
            (
                json!({"model": "nemochonk-nano-95b-a7b", "stream": true}),
                false,
                vec![
                    (9, vec![]),
                    (11, b"fn1".to_vec()),
                    (32, vec![]),
                    (12, b"{\"x\":1}".to_vec()),
                    (9, vec![]),
                    (13, b"fn2".to_vec()),
                    (32, vec![]),
                    (14, b"{\"y\":".to_vec()),
                ],
                "length",
            ),
            // 8. Empty generation (0 tokens) for all 4 combinations
            (
                json!({"model": "nano", "stream": false}),
                false,
                vec![],
                "stop",
            ),
            (
                json!({"model": "nano", "stream": true}),
                false,
                vec![],
                "stop",
            ),
            (
                json!({"model": "claude-nano", "stream": false}),
                true,
                vec![],
                "stop",
            ),
            (
                json!({"model": "claude-nano", "stream": true}),
                true,
                vec![],
                "stop",
            ),
            // 9. Anthropic stream with stop_sequences hit mid-text
            (
                json!({"model": "claude-nano", "stream": true, "stop_sequences": ["\n\nHuman:", "END"]}),
                true,
                vec![
                    (10, b"Hello\n".to_vec()),
                    (11, b"\nHuman: next".to_vec()),
                    (12, b"after".to_vec()),
                ],
                "stop",
            ),
        ];

        let py_in: Vec<Value> = scenarios
            .iter()
            .map(|(body, claude, toks, reason)| {
                let tvals: Vec<Value> = toks
                    .iter()
                    .map(|(id, b)| json!({"id": id, "bytes": b}))
                    .collect();
                json!({
                    "body": body,
                    "claude": claude,
                    "meta": meta,
                    "tokens": tvals,
                    "reason": reason,
                    "timings": timings,
                })
            })
            .collect();

        let mut child = Command::new("python3")
            .arg("-c")
            .arg(py_driver)
            .arg(&py_file)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn python3");
        {
            use std::io::Write;
            let stdin = child.stdin.as_mut().unwrap();
            stdin
                .write_all(serde_json::to_string(&py_in).unwrap().as_bytes())
                .unwrap();
        }
        let py_out = child.wait_with_output().expect("wait python3");
        assert!(
            py_out.status.success(),
            "python3 failed: {}",
            String::from_utf8_lossy(&py_out.stderr)
        );
        let py_res: Vec<Value> = serde_json::from_slice(&py_out.stdout).expect("parse py output");
        assert_eq!(py_res.len(), scenarios.len());

        use base64::{engine::general_purpose::STANDARD, Engine as _};
        for (idx, ((body, claude, toks, reason), py_item)) in
            scenarios.iter().zip(py_res.iter()).enumerate()
        {
            let tok_refs: Vec<(u32, &[u8])> =
                toks.iter().map(|(id, b)| (*id, b.as_slice())).collect();
            let (rust_raw, rust_stops) =
                run_rust(body, *claude, &meta, &tok_refs, reason, timings.clone());
            let py_raw = STANDARD
                .decode(py_item["raw_b64"].as_str().unwrap())
                .unwrap();
            let py_stops: Vec<bool> = py_item["stops"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_bool().unwrap())
                .collect();

            assert_eq!(rust_stops, py_stops, "scenario #{idx} stop flags mismatch");

            if body["stream"] == true {
                let mut rf = parse_sse(&rust_raw);
                let mut pf = parse_sse(&py_raw);
                normalize_frames(&mut rf);
                normalize_frames(&mut pf);
                assert_eq!(rf, pf, "scenario #{idx} SSE frames mismatch");
                // Also assert exact key ordering on every SSE JSON object!
                for (fi, (a, b)) in rf.iter().zip(pf.iter()).enumerate() {
                    if let (Frame::Sse { data: da, .. }, Frame::Sse { data: db, .. }) = (a, b) {
                        assert_eq!(
                            serde_json::to_string(da).unwrap(),
                            serde_json::to_string(db).unwrap(),
                            "scenario #{idx} frame #{fi} key order mismatch"
                        );
                    }
                }
            } else {
                let mut rv: Value = serde_json::from_slice(&rust_raw).expect("rust JSON");
                let mut pv: Value = serde_json::from_slice(&py_raw).expect("python JSON");
                normalize(&mut rv);
                normalize(&mut pv);
                assert_eq!(rv, pv, "scenario #{idx} JSON mismatch");
                assert_eq!(
                    serde_json::to_string(&rv).unwrap(),
                    serde_json::to_string(&pv).unwrap(),
                    "scenario #{idx} JSON key order mismatch"
                );
            }
        }
    }
}
