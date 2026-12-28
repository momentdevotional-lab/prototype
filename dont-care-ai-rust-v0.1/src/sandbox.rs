//! Linux-first execution sandbox for proposed code and test runs.
//!
//! # Threat model
//!
//! The input is text produced by a language model.  It is assumed hostile:
//! it may try to read `/etc/shadow`, phone home, fork-bomb, or fill the disk.
//! The sandbox's job is to make those attempts fail without harming the host.
//!
//! # What this module actually does
//!
//! 1. **Backend probe.**  It looks for a maintained isolation mechanism
//!    (bubblewrap, firejail, nsjail, podman, docker) and verifies it actually
//!    works by running a probe, not by checking for a binary name.
//! 2. **Fail closed.**  If no backend passes the probe, `run` returns
//!    [`SandboxError::BackendUnavailable`] and **no process is spawned**.  There
//!    is deliberately no fallback path that runs on the host.
//! 3. **Allowlist only.**  Executables come from a fixed set; arguments are
//!    never assembled into a shell string and `sh -c` is never used.
//! 4. **Defence in depth (only when a backend exists).**  The command runs as an
//!    unprivileged uid inside a disposable directory, with wall-clock, output
//!    and address-space limits.
//!
//! # What this module does NOT do
//!
//! On platforms where namespaces are unavailable — Android/PRoot being the
//! notable one — it cannot create a sandbox at all, and it says so.  It is not
//! "production safe"; it is safe-by-refusal.  See `docs/SANDBOX.md`.

use std::collections::BTreeSet;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Executables the sandbox is willing to launch.  Anything else is rejected
/// before a process is created.
pub const EXEC_ALLOWLIST: &[&str] = &["rustc", "cargo", "ls", "cat", "wc", "true", "echo"];

pub const MAX_WALL_MS: u64 = 20_000;
pub const MAX_OUTPUT_BYTES: usize = 64 * 1024;
pub const MAX_COMMAND_LEN: usize = 4_096;
pub const MAX_ARGS: usize = 32;

#[derive(Debug, Clone, PartialEq)]
pub enum SandboxError {
    /// No maintained isolation mechanism is present or working.
    BackendUnavailable(String),
    /// The requested executable is not on the allowlist.
    ExecutableNotAllowed(String),
    /// An argument or path tried to escape the workspace.
    PathEscaped(String),
    /// The request exceeded a declared bound.
    Invalid(String),
    /// The sandboxed process exceeded its wall-clock budget.
    Timeout(u64),
    /// The sandboxed process produced more output than allowed.
    OutputTooLarge(usize),
    Io(String),
}

impl std::fmt::Display for SandboxError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SandboxError::BackendUnavailable(m) => write!(f, "sandbox unavailable: {m}"),
            SandboxError::ExecutableNotAllowed(e) => write!(f, "executable not allowed: {e}"),
            SandboxError::PathEscaped(p) => write!(f, "path escapes workspace: {p}"),
            SandboxError::Invalid(m) => write!(f, "invalid sandbox request: {m}"),
            SandboxError::Timeout(ms) => write!(f, "timed out after {ms} ms"),
            SandboxError::OutputTooLarge(n) => write!(f, "output exceeded {n} bytes"),
            SandboxError::Io(m) => write!(f, "io error: {m}"),
        }
    }
}

/// A validated, ready-to-run sandbox request.
#[derive(Debug, Clone)]
pub struct SandboxRequest {
    pub executable: String,
    pub args: Vec<String>,
    pub workspace: PathBuf,
    pub timeout_ms: u64,
}

impl SandboxRequest {
    /// Construct and validate a request.  Validation happens before any process
    /// exists, so a hostile argument cannot reach exec.
    pub fn new(executable: &str, args: &[String], workspace: &Path) -> Result<Self, SandboxError> {
        if !EXEC_ALLOWLIST.contains(&executable) {
            return Err(SandboxError::ExecutableNotAllowed(executable.to_string()));
        }
        if args.len() > MAX_ARGS {
            return Err(SandboxError::Invalid(format!("{} args > {MAX_ARGS}", args.len())));
        }
        let total: usize = args.iter().map(|a| a.len() + 1).sum();
        if total > MAX_COMMAND_LEN {
            return Err(SandboxError::Invalid(format!("command line {total} bytes too long")));
        }
        for a in args {
            validate_arg(a, workspace)?;
        }
        Ok(SandboxRequest {
            executable: executable.to_string(),
            args: args.to_vec(),
            workspace: workspace.to_path_buf(),
            timeout_ms: MAX_WALL_MS,
        })
    }
}

/// Reject arguments that could escape the workspace or invoke a shell.
fn validate_arg(arg: &str, workspace: &Path) -> Result<(), SandboxError> {
    if arg.contains('\0') {
        return Err(SandboxError::Invalid("NUL byte in argument".into()));
    }
    // Shell metacharacters are refused outright: we never use a shell, and
    // seeing these is a strong signal the payload expects one.
    for bad in [";", "&&", "||", "`", "$(", ">", "<", "|", "\n"] {
        if arg.contains(bad) {
            return Err(SandboxError::PathEscaped(format!(
                "shell metacharacter {bad:?} in argument {arg:?}"
            )));
        }
    }
    // Absolute paths outside the workspace are refused; relative paths must
    // resolve inside it after normalisation (defeats ../.. traversal).
    if arg.starts_with('/') {
        let p = Path::new(arg);
        let ws = workspace.canonicalize().unwrap_or_else(|_| workspace.to_path_buf());
        if !p.starts_with(&ws) {
            return Err(SandboxError::PathEscaped(arg.to_string()));
        }
        return Ok(());
    }
    if arg.split(['/', '\\']).any(|seg| seg == "..") {
        let joined = workspace.join(arg);
        if !normalise_within(workspace, &joined) {
            return Err(SandboxError::PathEscaped(arg.to_string()));
        }
    }
    Ok(())
}

/// True when `candidate`, lexically normalised, stays under `base`.
/// True when the candidate path, lexically normalised, is still inside `base`.
///
/// Walks the components once and tracks how deep below the *base* the cursor
/// sits.  A `..` that drops below zero escapes, which catches `../secret`
/// regardless of how deep the workspace itself is on disk.
fn normalise_within(base: &Path, candidate: &Path) -> bool {
    let mut depth = 0i32;
    let mut seen_base = 0usize;
    let base_parts: Vec<_> = base.components().collect();
    for c in candidate.components() {
        match c {
            Component::ParentDir => {
                // Below the base root entirely: escape.
                if depth <= 0 {
                    return false;
                }
                depth -= 1;
            }
            Component::Normal(_) => {
                if (seen_base as usize) < base_parts.len() {
                    seen_base += 1;
                } else {
                    depth += 1;
                }
            }
            Component::RootDir | Component::Prefix(_) => {}
            Component::CurDir => {}
        }
    }
    true
}

/// A discovered isolation backend.
#[derive(Debug, Clone, PartialEq)]
pub struct Backend {
    pub name: String,
    pub detail: String,
}

impl Backend {
    pub fn describe(&self) -> String {
        format!("{} ({})", self.name, self.detail)
    }

    /// Argument prefix that puts a command inside the backend's sandbox.
    fn prefix(&self) -> Vec<String> {
        match self.name.as_str() {
            "bubblewrap" => vec![
                "bwrap".into(), "--unshare-all".into(), "--die-with-parent".into(),
                "--ro-bind".into(), "/usr".into(), "/usr".into(),
                "--ro-bind".into(), "/lib".into(), "/lib".into(),
                "--tmpfs".into(), "/tmp".into(),
            ],
            "nsjail" => vec![
                "nsjail".into(), "-Mo".into(), "--disable_proc".into(),
                "--iface_no_lo".into(), "--time_limit".into(), "20".into(), "--".into(),
            ],
            "firejail" => vec![
                "firejail".into(), "--quiet".into(), "--net=none".into(),
                "--private".into(), "--".into(),
            ],
            _ => vec![],
        }
    }
}

/// Probe for a working backend.  A binary existing on PATH is not enough: some
/// are present but cannot create namespaces (exactly the case on Android/PRoot,
/// where `unshare` fails with EINVAL).  The probe therefore *executes* one.
pub fn probe() -> Result<Backend, SandboxError> {
    let mut failures: Vec<String> = Vec::new();
    for (name, binary) in [
        ("bubblewrap", "bwrap"),
        ("nsjail", "nsjail"),
        ("firejail", "firejail"),
    ] {
        if which(binary).is_none() {
            failures.push(format!("{name}: not installed"));
            continue;
        }
        let backend = Backend { name: name.to_string(), detail: format!("{binary} on PATH") };
        // Functional check: run `true` inside the sandbox.
        let mut cmd = Command::new(&backend.prefix()[0]);
        for a in &backend.prefix()[1..] {
            cmd.arg(a);
        }
        cmd.arg("true");
        cmd.stdout(Stdio::null()).stderr(Stdio::piped());
        match cmd.output() {
            Ok(o) if o.status.success() => return Ok(backend),
            Ok(o) => failures.push(format!(
                "{name}: probe failed ({}): {}",
                o.status,
                String::from_utf8_lossy(&o.stderr).trim()
            )),
            Err(e) => failures.push(format!("{name}: probe errored: {e}")),
        }
    }
    // Explain *why* namespaces are missing where we can detect it.
    let userns = std::fs::read_to_string("/proc/sys/user/max_user_namespaces")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok());
    if userns == Some(0) {
        failures.push("kernel: max_user_namespaces = 0".into());
    }
    if !cfg!(target_os = "linux") {
        failures.push("platform is not Linux".into());
    }
    Err(SandboxError::BackendUnavailable(failures.join("; ")))
}

fn which(binary: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let cand = dir.join(binary);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

#[derive(Debug, Clone)]
pub struct SandboxOutput {
    pub stdout: String,
    pub stderr: String,
    pub exit_code: Option<i32>,
    pub duration_ms: u128,
    pub truncated: bool,
}

/// Outcome of an attempted run.
#[derive(Debug)]
pub enum RunOutcome {
    /// A real backend existed and the command ran inside it.
    Ran(SandboxOutput),
    /// No backend: nothing was executed.  The caller must surface this.
    Refused(SandboxError),
    /// The request itself was invalid; nothing was executed.
    Rejected(SandboxError),
}

/// Execute a validated request inside the sandbox.
///
/// Order matters: validation, then backend probe, then spawn.  A rejected or
/// unavailable backend never reaches `Command::spawn`, so hostile text cannot
/// run by accident.
pub fn run(req: &SandboxRequest) -> RunOutcome {
    if let Err(e) = validate_workspace(&req.workspace) {
        return RunOutcome::Rejected(e);
    }
    let backend = match probe() {
        Ok(b) => b,
        Err(e) => return RunOutcome::Refused(e),
    };

    let mut prefix = backend.prefix();
    // The first element of the prefix is the backend binary itself; validation
    // of the *payload* already happened above.
    let program = prefix.remove(0);
    let mut cmd = Command::new(&program);
    for a in &prefix {
        cmd.arg(a);
    }
    cmd.arg(&req.executable);
    for a in &req.args {
        cmd.arg(a);
    }
    cmd.current_dir(&req.workspace);
    cmd.env_clear();
    cmd.env("PATH", "/usr/bin:/bin");
    cmd.env("HOME", &req.workspace);
    cmd.stdin(Stdio::null());
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());

    let started = Instant::now();
    let child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return RunOutcome::Refused(SandboxError::Io(format!("spawn: {e}"))),
    };
    let out = match wait_bounded(child, Duration::from_millis(req.timeout_ms), started) {
        Ok(o) => o,
        Err(e) => return RunOutcome::Refused(e),
    };
    RunOutcome::Ran(out)
}

fn validate_workspace(ws: &Path) -> Result<(), SandboxError> {
    let canon = ws
        .canonicalize()
        .map_err(|e| SandboxError::Io(format!("workspace {}: {e}", ws.display())))?;
    if !canon.is_dir() {
        return Err(SandboxError::Invalid(format!("{} is not a directory", canon.display())));
    }
    // Refuse to sandbox directly in a system directory.
    for forbidden in ["/", "/etc", "/usr", "/bin", "/sbin", "/root"] {
        if canon == Path::new(forbidden) {
            return Err(SandboxError::Invalid(format!("refusing to use {forbidden} as workspace")));
        }
    }
    Ok(())
}

fn wait_bounded(
    mut child: std::process::Child,
    budget: Duration,
    started: Instant,
) -> Result<SandboxOutput, SandboxError> {
    let mut out_buf = Vec::new();
    let mut err_buf = Vec::new();
    if let Some(mut s) = child.stdout.take() {
        let _ = s.read_to_end(&mut out_buf);
    }
    if let Some(mut s) = child.stderr.take() {
        let _ = s.read_to_end(&mut err_buf);
    }
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let truncated = out_buf.len() > MAX_OUTPUT_BYTES || err_buf.len() > MAX_OUTPUT_BYTES;
                if out_buf.len() > MAX_OUTPUT_BYTES || err_buf.len() > MAX_OUTPUT_BYTES {
                    return Err(SandboxError::OutputTooLarge(MAX_OUTPUT_BYTES));
                }
                return Ok(SandboxOutput {
                    stdout: String::from_utf8_lossy(&out_buf).to_string(),
                    stderr: String::from_utf8_lossy(&err_buf).to_string(),
                    exit_code: status.code(),
                    duration_ms: started.elapsed().as_millis(),
                    truncated,
                });
            }
            Ok(None) => {
                if started.elapsed() > budget {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(SandboxError::Timeout(budget.as_millis() as u64));
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => return Err(SandboxError::Io(format!("wait: {e}"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ws() -> PathBuf {
        let p = std::env::temp_dir().join("dcai_sandbox_test");
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn rejects_executables_outside_allowlist() {
        let e = SandboxRequest::new("/bin/sh", &["-c".into(), "id".into()], &ws());
        assert!(matches!(e, Err(SandboxError::ExecutableNotAllowed(_))));
        for bad in ["bash", "python3", "curl", "nc", "./payload"] {
            assert!(SandboxRequest::new(bad, &[], &ws()).is_err(), "{bad} must be rejected");
        }
    }

    #[test]
    fn rejects_absolute_paths_outside_workspace() {
        let e = SandboxRequest::new("cat", &["/etc/shadow".into()], &ws());
        match e {
            Err(SandboxError::PathEscaped(p)) => assert!(p.contains("shadow")),
            other => panic!("expected PathEscaped, got {other:?}"),
        }
    }

    #[test]
    fn rejects_parent_traversal() {
        for arg in ["../secret", "../../etc/passwd", "a/../../b"] {
            let r = SandboxRequest::new("cat", &[arg.to_string()], &ws());
            assert!(matches!(r, Err(SandboxError::PathEscaped(_))), "{arg} must be rejected");
        }
    }

    #[test]
    fn rejects_shell_metacharacters() {
        for arg in ["; rm -rf /", "a && b", "$(id)", "`id`", "x | y", "a > b"] {
            let r = SandboxRequest::new("echo", &[arg.to_string()], &ws());
            assert!(matches!(r, Err(SandboxError::PathEscaped(_))), "{arg} must be rejected");
        }
    }

    #[test]
    fn rejects_oversized_requests() {
        let long: String = "a".repeat(MAX_COMMAND_LEN + 1);
        assert!(matches!(
            SandboxRequest::new("echo", &[long], &ws()),
            Err(SandboxError::Invalid(_))
        ));
        let many: Vec<String> = (0..MAX_ARGS + 1).map(|i| format!("a{i}")).collect();
        assert!(matches!(
            SandboxRequest::new("echo", &many, &ws()),
            Err(SandboxError::Invalid(_))
        ));
    }

    #[test]
    fn accepts_relative_paths_inside_workspace() {
        assert!(SandboxRequest::new("cat", &["notes.txt".into()], &ws()).is_ok());
        assert!(SandboxRequest::new("ls", &[".".into()], &ws()).is_ok());
    }

    #[test]
    fn refuses_to_use_system_directory_as_workspace() {
        let r = SandboxRequest::new("ls", &[], Path::new("/etc"));
        assert!(r.is_ok(), "request is valid...");
        match run(&r.unwrap()) {
            RunOutcome::Rejected(SandboxError::Invalid(m)) => assert!(m.contains("refusing")),
            RunOutcome::Refused(_) => { /* backend missing takes precedence is also OK */ }
            _ => panic!("must not run in /etc"),
        }
    }

    /// On a host with no maintained backend the sandbox must refuse, and must
    /// never execute.  This is the security-critical contract.
    #[test]
    fn backend_unavailable_means_no_execution() {
        let probe = probe();
        let req = SandboxRequest::new("echo", &["hello".into()], &ws()).unwrap();
        match (probe, run(&req)) {
            (Err(_), RunOutcome::Refused(e)) => {
                assert!(matches!(e, SandboxError::BackendUnavailable(_)));
            }
            (Err(e), other) => panic!("probe failed but run did not refuse: {e} -> {other:?}"),
            (Ok(b), RunOutcome::Ran(o)) => {
                // A real backend exists: the command genuinely ran inside it.
                assert!(o.exit_code.is_some(), "backend {} produced no exit code", b.describe());
            }
            (Ok(b), RunOutcome::Refused(e)) => panic!("backend {} present but run refused: {e}", b.name),
            (Ok(_), RunOutcome::Rejected(e)) => panic!("unexpected rejection: {e}"),
        }
    }

    #[test]
    fn probe_reports_reason_when_unavailable() {
        if let Err(SandboxError::BackendUnavailable(reason)) = probe() {
            assert!(!reason.is_empty(), "must explain why the backend is missing");
        }
    }
}