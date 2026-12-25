//! NAS1: one length-delimited request, then metadata, raw tokens and done.
//! Only the private child pipe uses this protocol.
use bytes::{Buf, Bytes, BytesMut};
use serde_json::Value;
use std::io;
use tokio::io::{AsyncRead, AsyncReadExt};

pub fn encode(req: Value) -> Result<Vec<u8>, String> {
    // Python's original request validator treats booleans as integers.
    let number = |key: &str| {
        req[key]
            .as_f64()
            .or_else(|| req[key].as_bool().map(|b| u8::from(b) as f64))
            .ok_or_else(|| format!("Invalid {key}"))
    };
    let mut out = Vec::with_capacity(1024);
    out.extend_from_slice(b"NAS1\0\0\0\0");
    out.extend_from_slice(&(number("limit")? as u32).to_le_bytes());
    out.extend_from_slice(&req["seed"].as_u64().ok_or("Invalid seed")?.to_le_bytes());
    for key in ["temperature", "min_p", "top_p", "repeat_penalty"] {
        out.extend_from_slice(&(number(key)? as f32).to_le_bytes());
    }
    for key in ["top_k", "repeat_last_n"] {
        out.extend_from_slice(&(number(key)? as u32).to_le_bytes());
    }
    debug_assert_eq!(out.len(), 44);
    for part in req["parts"].as_array().ok_or("Expected prompt parts")? {
        if let Some(s) = part.as_str() {
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        } else {
            let id = part
                .as_u64()
                .filter(|n| *n < 262144)
                .ok_or("Invalid control ID")?;
            out.extend_from_slice(&(0x8000_0000 | id as u32).to_le_bytes());
        }
        if out.len() > 44 + (32 << 20) {
            return Err("Prompt too large".into());
        }
    }
    let size = (out.len() - 44) as u32;
    out[4..8].copy_from_slice(&size.to_le_bytes());
    Ok(out)
}

#[derive(Debug, PartialEq)]
pub enum Frame {
    Ready,
    Error(&'static str),
    Meta(u32, u32),
    Token(u32, Bytes),
    Done(&'static str),
}
pub struct Reader<R> {
    source: R,
    buf: BytesMut,
}
impl<R: AsyncRead + Unpin> Reader<R> {
    pub fn new(source: R) -> Self {
        Self {
            source,
            buf: BytesMut::with_capacity(8192),
        }
    }
    async fn fill(&mut self, n: usize) -> io::Result<()> {
        while self.buf.len() < n {
            if self.buf.capacity() < n {
                self.buf.reserve(8192);
            }
            if self.source.read_buf(&mut self.buf).await? == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "worker exited",
                ));
            }
        }
        Ok(())
    }
    // Never consume a partial record. A disconnect may drop this future at
    // either await and restart it to drain the in-flight generation.
    pub async fn next(&mut self) -> io::Result<Frame> {
        self.fill(8).await?;
        let mut header = &self.buf[..8];
        let (tag, v) = (header.get_u32_le(), header.get_u32_le());
        let event = match (tag, v) {
            (0xfffffff0, 1) => Frame::Ready,
            (0xfffffff1, 1) => Frame::Error("Prompt exceeds 65535 tokens or invalid Tekken input"),
            (0xfffffff1, 2) => Frame::Error("Empty output budget"),
            (0xfffffff1, 3) => Frame::Error("Invalid sampling parameters"),
            (0xfffffff2, 0) => Frame::Done("stop"),
            (0xfffffff2, 1) => Frame::Done("length"),
            (0x80000001..=0x8000ffff, _) if v < (tag & 65535) => Frame::Meta(tag & 65535, v),
            (0..=262143, 0..=1024) => {
                self.fill(8 + v as usize).await?;
                self.buf.advance(8);
                return Ok(Frame::Token(tag, self.buf.split_to(v as usize).freeze()));
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid NAS1 frame",
                ))
            }
        };
        self.buf.advance(8);
        Ok(event)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::AsyncWriteExt;
    #[tokio::test]
    async fn cancel_between_header_and_payload() {
        let (mut w, r) = tokio::io::duplex(64);
        let mut reader = Reader::new(r);
        w.write_all(b"\x01\0\0\0\x03\0\0\0\n").await.unwrap();
        tokio::select! {biased; _=reader.next()=>panic!("partial token returned"), _=tokio::task::yield_now()=>{}}
        w.write_all(b"\0\xff\xf2\xff\xff\xff\0\0\0\0")
            .await
            .unwrap();
        assert_eq!(
            reader.next().await.unwrap(),
            Frame::Token(1, Bytes::from_static(b"\n\0\xff"))
        );
        assert_eq!(reader.next().await.unwrap(), Frame::Done("stop"));
    }
    #[tokio::test]
    async fn reject_truncated_or_oversized() {
        for raw in [
            &b"\x01\0\0\0\x01\x04\0\0"[..],
            b"\0\0",
            b"\x01\0\0\0\x02\0\0\0x",
        ] {
            assert!(Reader::new(raw).next().await.is_err());
        }
    }
}
