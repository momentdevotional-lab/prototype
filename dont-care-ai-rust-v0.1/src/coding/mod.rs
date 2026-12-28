//! Future coding assistance. Never execute generated code on the host; add a sandbox first.
#[derive(Debug, Clone)]
pub struct CodeTask { pub language: String, pub request: String }
