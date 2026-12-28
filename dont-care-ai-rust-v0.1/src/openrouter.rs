#![allow(dead_code)]
//! Rust HTTP client for OpenRouter (exclusive external teacher provider).
//! Never prints, logs or persists the API key. Uses curl as the transport
//! layer from Rust; no Python, JS or external ML frameworks.

use std::env;
use std::io::Write;
use std::process::{Command, Stdio};
use std::time::Duration;

pub const TEACHER_MODEL: &str = "nvidia/nemotron-3-ultra-550b-a55b:free";
pub const API_URL: &str = "https://openrouter.ai/api/v1/chat/completions";

#[derive(Clone, Debug)]
pub struct TeacherConfig {
    pub model: String,
    pub max_tokens: u32,
    pub temperature: f32,
    pub max_requests: usize,
    pub max_retries: u32,
    pub timeout_secs: u64,
}

impl Default for TeacherConfig {
    fn default() -> Self {
        TeacherConfig {
            model: TEACHER_MODEL.to_string(),
            max_tokens: 384,
            temperature: 0.3,
            max_requests: 200,
            max_retries: 3,
            timeout_secs: 90,
        }
    }
}

pub struct OpenRouterClient {
    key: String,
    cfg: TeacherConfig,
    requests_made: usize,
}

impl OpenRouterClient {
    pub fn from_env(cfg: TeacherConfig) -> Result<Self, String> {
        let key = env::var("OPENROUTER_API_KEY")
            .map_err(|_| "OPENROUTER_API_KEY is not set".to_string())?;
        if !key.starts_with("sk-or-") {
            return Err("OPENROUTER_API_KEY does not look like an OpenRouter key".to_string());
        }
        Ok(OpenRouterClient { key, cfg, requests_made: 0 })
    }

    pub fn requests_made(&self) -> usize {
        self.requests_made
    }

    /// One bounded chat completion request. Returns the assistant text only.
    /// Retries on 429/5xx with backoff; never prints the key or raw headers.
    pub fn complete(&mut self, system: &str, user: &str) -> Result<String, String> {
        if self.requests_made >= self.cfg.max_requests {
            return Err("request limit reached".to_string());
        }
        let body = serde_jsonish::chat_body(&self.cfg.model, system, user,
                                            self.cfg.max_tokens, self.cfg.temperature);
        for attempt in 0..=self.cfg.max_retries {
            self.requests_made += 1;
            let mut child = Command::new("curl")
                .arg("-sS")
                .arg("--max-time").arg(self.cfg.timeout_secs.to_string())
                .arg("-X").arg("POST")
                .arg(API_URL)
                .arg("-H").arg("Content-Type: application/json")
                .arg("-H").arg(format!("Authorization: Bearer {}", self.key))
                .arg("-H").arg("HTTP-Referer: https://github.com/momentdevotional-lab/proof")
                .arg("-H").arg("X-Title: dont-care-ai-trigno")
                .arg("--data-binary").arg("@-")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|e| format!("curl spawn failed: {e}"))?;
            child.stdin.as_mut().unwrap().write_all(body.as_bytes())
                .map_err(|e| format!("curl stdin failed: {e}"))?;
            let out = child.wait_with_output()
                .map_err(|e| format!("curl wait failed: {e}"))?;
            let text = String::from_utf8_lossy(&out.stdout).to_string();
            if let Some(content) = serde_jsonish::extract_choice(&text) {
                return Ok(content);
            }
            if serde_jsonish::is_rate_limit(&text) {
                std::thread::sleep(Duration::from_secs(2 + 2 * attempt as u64));
                continue;
            }
            return Err(serde_jsonish::extract_error(&text));
        }
        Err("retries exhausted".to_string())
    }
}

/// Minimal JSON construction/parsing for the chat-completions envelope.
/// Avoids any external crate dependency.
pub mod serde_jsonish {
    pub fn escape(s: &str) -> String {
        let mut o = String::with_capacity(s.len());
        for ch in s.chars() {
            match ch {
                '"' => o.push_str("\\\""),
                '\\' => o.push_str("\\\\"),
                '\n' => o.push_str("\\n"),
                '\r' => o.push_str("\\r"),
                '\t' => o.push_str("\\t"),
                c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
                c => o.push(c),
            }
        }
        o
    }

    pub fn unescape(s: &str) -> String {
        let mut o = String::with_capacity(s.len());
        let mut it = s.chars().peekable();
        while let Some(c) = it.next() {
            if c != '\\' { o.push(c); continue; }
            match it.next() {
                Some('n') => o.push('\n'),
                Some('r') => o.push('\r'),
                Some('t') => o.push('\t'),
                Some('"') => o.push('"'),
                Some('\\') => o.push('\\'),
                Some('u') => {
                    let hex: String = it.by_ref().take(4).collect();
                    if let Ok(v) = u32::from_str_radix(&hex, 16) {
                        if let Some(ch) = char::from_u32(v) { o.push(ch); }
                    }
                }
                Some(other) => o.push(other),
                None => {}
            }
        }
        o
    }

    pub fn chat_body(model: &str, system: &str, user: &str, max_tokens: u32, temp: f32) -> String {
        format!(
            "{{\"model\":\"{}\",\"messages\":[{{\"role\":\"system\",\"content\":\"{}\"}},{{\"role\":\"user\",\"content\":\"{}\"}}],\"max_tokens\":{},\"temperature\":{},\"reasoning\":{{\"effort\":\"none\"}}}}",
            escape(model), escape(system), escape(user), max_tokens, temp
        )
    }

    /// Extract `choices[0].message.content` from a chat-completions response.
    pub fn extract_choice(body: &str) -> Option<String> {
        let msg = body.find("\"message\"")?;
        let tail = &body[msg..];
        let c = tail.find("\"content\"")?;
        let tail = &tail[c..];
        let colon = tail.find(':')?;
        let tail = tail[colon + 1..].trim_start();
        if !tail.starts_with('"') { return None; }
        let mut out = String::new();
        let mut esc = false;
        for ch in tail[1..].chars() {
            if esc { out.push('\\'); out.push(ch); esc = false; continue; }
            if ch == '\\' { esc = true; continue; }
            if ch == '"' { break; }
            out.push(ch);
        }
        let s = unescape(&out);
        if s.trim().is_empty() { None } else { Some(s) }
    }

    pub fn is_rate_limit(body: &str) -> bool {
        body.contains("429") || body.contains("rate_limit") || body.contains("Rate limit")
    }

    pub fn extract_error(body: &str) -> String {
        let mut msg = "OpenRouter error".to_string();
        if let Some(i) = body.find("\"message\"") {
            let t = &body[i..];
            if let Some(c) = t.find(':') {
                let t = t[c + 1..].trim_start();
                if t.starts_with('"') {
                    let mut o = String::new();
                    for ch in t[1..].chars() {
                        if ch == '"' { break; }
                        o.push(ch);
                    }
                    msg = unescape(&o);
                }
            }
        }
        // Never include the request body or key in the error string.
        msg
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn json_escape_round_trip() {
        let s = "say \"hi\"\n\\ path\tend";
        assert_eq!(serde_jsonish::unescape(&serde_jsonish::escape(s)), s);
    }
    #[test]
    fn extract_choice_works() {
        let body = r#"{"id":"x","choices":[{"message":{"role":"assistant","content":"Hello \"world\"\nline2"},"finish_reason":"stop"}]}"#;
        assert_eq!(serde_jsonish::extract_choice(body).unwrap(), "Hello \"world\"\nline2");
    }
    #[test]
    fn never_exposes_key_in_error() {
        let e = serde_jsonish::extract_error(r#"{"error":{"message":"Invalid API key","code":401}}"#);
        assert_eq!(e, "Invalid API key");
        assert!(!e.contains("sk-or-"));
    }
}
