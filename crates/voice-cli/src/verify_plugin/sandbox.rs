//! Isolated subprocess execution, immutable plugin snapshot pinning, and control-pipe authorization.

#[cfg(unix)]
use std::collections::HashSet;
#[cfg(unix)]
use std::ffi::{c_void, CStr};
#[cfg(unix)]
use std::io::Read;
#[cfg(unix)]
use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::process::{Command, Stdio};
#[cfg(unix)]
use std::time::{Duration, Instant};

#[cfg(unix)]
use serde_json::{json, Value};

#[cfg(unix)]
use super::elf::{audit_elf64_bytes, is_safe_dso_basename, parse_elf64_dynamic_needed_strict, MAX_ELF_BYTES};
#[cfg(unix)]
use super::{parse_hex_fp16, sha256_hex, CaseOutcome, DynamicCaseSpec};
use super::VerifyOptions;

#[cfg(unix)]
const MAX_PIPE_CAPTURE_BYTES: usize = 64 * 1024;
#[cfg(unix)]
const CTRL_FD_ENV: &str = "BELLBIRD_VERIFY_CTRL_FD";
#[cfg(unix)]
const MAX_AUTH_JOB_BYTES: usize = 8192;
#[cfg(unix)]
const MAX_STAGED_DEPS: usize = 32;

/// Apply conservative CPU rlimit AND wall-clock SIGALRM deadline inside isolated child
/// subprocesses, failing closed on any rlimit error.
#[cfg(unix)]
pub(crate) fn apply_child_rlimits(timeout_ms: u64) -> Result<(), String> {
    let clamped_ms = timeout_ms.clamp(500, 60_000);
    let wall_secs = clamped_ms.div_ceil(1000).saturating_add(2);
    let cpu_secs = wall_secs as libc::rlim_t;
    let rlim_cpu = libc::rlimit {
        rlim_cur: cpu_secs,
        rlim_max: cpu_secs,
    };
    let rc = unsafe { libc::setrlimit(libc::RLIMIT_CPU, &rlim_cpu) };
    if rc != 0 {
        return Err(format!(
            "setrlimit(RLIMIT_CPU={cpu_secs}) failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    // Worker-side wall-clock safety net so blocking syscalls / sleeps also terminate deterministically.
    unsafe {
        libc::alarm(wall_secs.min(u32::MAX as u64) as u32);
    }
    Ok(())
}

#[cfg(not(unix))]
pub(crate) fn apply_child_rlimits(_timeout_ms: u64) -> Result<(), String> {
    Ok(())
}

#[cfg(unix)]
#[derive(Debug, Clone)]
pub(crate) struct StagedDep {
    pub(crate) name: String,
    pub(crate) sha256: String,
    pub(crate) dev: u64,
    pub(crate) ino: u64,
    pub(crate) size: u64,
}

#[derive(Debug)]
pub(crate) struct ChildAuthJob {
    pub(crate) case_name: String,
    pub(crate) nonce: String,
    pub(crate) snapshot_so_path: String,
    #[cfg(unix)]
    pub(crate) expected_sha256: String,
    #[cfg(unix)]
    pub(crate) expected_dev: u64,
    #[cfg(unix)]
    pub(crate) expected_ino: u64,
    #[cfg(unix)]
    pub(crate) expected_size: u64,
    #[cfg(unix)]
    pub(crate) staged_deps: Vec<StagedDep>,
    pub(crate) runtime_dir: Option<String>,
    pub(crate) target_tag: Option<String>,
    pub(crate) model_fp: [u8; 16],
    pub(crate) case_timeout_ms: u64,
    pub(crate) ref_vel: Option<String>,
    pub(crate) min_cosine: f64,
    pub(crate) min_snr_db: f64,
}

#[cfg(unix)]
impl ChildAuthJob {
    fn to_json_bytes(&self) -> Result<Vec<u8>, String> {
        let mut fp_hex = String::with_capacity(32);
        for b in &self.model_fp {
            use std::fmt::Write;
            let _ = write!(&mut fp_hex, "{b:02x}");
        }
        let deps_json: Vec<Value> = self
            .staged_deps
            .iter()
            .map(|d| {
                json!({
                    "name": d.name,
                    "sha256": d.sha256,
                    "dev": d.dev,
                    "ino": d.ino,
                    "size": d.size,
                })
            })
            .collect();
        let val = json!({
            "case_name": self.case_name,
            "nonce": self.nonce,
            "snapshot_so_path": self.snapshot_so_path,
            "expected_sha256": self.expected_sha256,
            "expected_dev": self.expected_dev,
            "expected_ino": self.expected_ino,
            "expected_size": self.expected_size,
            "staged_deps": deps_json,
            "runtime_dir": self.runtime_dir,
            "target_tag": self.target_tag,
            "model_fp": fp_hex,
            "case_timeout_ms": self.case_timeout_ms.clamp(500, 60_000),
            "ref_vel": self.ref_vel,
            "min_cosine": self.min_cosine,
            "min_snr_db": self.min_snr_db,
        });
        serde_json::to_vec(&val).map_err(|e| e.to_string())
    }

    fn from_json_bytes(bytes: &[u8]) -> Result<Self, String> {
        let v: Value = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        let str_field = |k: &str| -> Result<String, String> {
            v.get(k)
                .and_then(Value::as_str)
                .map(str::to_string)
                .ok_or_else(|| format!("missing string field `{k}`"))
        };
        let opt_str_field = |k: &str| -> Option<String> {
            v.get(k).and_then(Value::as_str).map(str::to_string)
        };
        let u64_field = |k: &str| -> Result<u64, String> {
            v.get(k)
                .and_then(Value::as_u64)
                .ok_or_else(|| format!("missing u64 field `{k}`"))
        };
        let f64_field = |k: &str| -> Result<f64, String> {
            v.get(k)
                .and_then(Value::as_f64)
                .filter(|x| x.is_finite())
                .ok_or_else(|| format!("missing finite f64 field `{k}`"))
        };
        let expected_sha256 = str_field("expected_sha256")?;
        if expected_sha256.len() != 64 || !expected_sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("invalid expected_sha256 in child auth job".to_string());
        }
        let mut staged_deps = Vec::new();
        if let Some(arr) = v.get("staged_deps").and_then(Value::as_array) {
            if arr.len() > MAX_STAGED_DEPS {
                return Err("staged_deps exceeds cap".to_string());
            }
            for item in arr {
                let name = item
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or("missing staged_dep name")?
                    .to_string();
                let sha256 = item
                    .get("sha256")
                    .and_then(Value::as_str)
                    .ok_or("missing staged_dep sha256")?
                    .to_string();
                if sha256.len() != 64 || !sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err("invalid staged_dep sha256".to_string());
                }
                let dev = item.get("dev").and_then(Value::as_u64).ok_or("missing staged_dep dev")?;
                let ino = item.get("ino").and_then(Value::as_u64).ok_or("missing staged_dep ino")?;
                let size = item.get("size").and_then(Value::as_u64).ok_or("missing staged_dep size")?;
                staged_deps.push(StagedDep {
                    name,
                    sha256,
                    dev,
                    ino,
                    size,
                });
            }
        }
        let model_fp = parse_hex_fp16(&str_field("model_fp")?)?;
        let case_timeout_ms = u64_field("case_timeout_ms")?.clamp(500, 60_000);
        Ok(Self {
            case_name: str_field("case_name")?,
            nonce: str_field("nonce")?,
            snapshot_so_path: str_field("snapshot_so_path")?,
            expected_sha256,
            expected_dev: u64_field("expected_dev")?,
            expected_ino: u64_field("expected_ino")?,
            expected_size: u64_field("expected_size")?,
            staged_deps,
            runtime_dir: opt_str_field("runtime_dir"),
            target_tag: opt_str_field("target_tag"),
            model_fp,
            case_timeout_ms,
            ref_vel: opt_str_field("ref_vel"),
            min_cosine: f64_field("min_cosine")?,
            min_snr_db: f64_field("min_snr_db")?,
        })
    }
}

#[cfg(unix)]
fn read_bounded<R: Read>(mut reader: R, cap: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut buf = [0u8; 4096];
    while out.len() < cap {
        let want = (cap - out.len()).min(buf.len());
        match reader.read(&mut buf[..want]) {
            Ok(0) => break,
            Ok(n) => out.extend_from_slice(&buf[..n]),
            Err(_) => break,
        }
    }
    out
}

#[cfg(unix)]
pub(crate) struct ImmutablePluginSnapshot {
    dir: PathBuf,
    so_path: PathBuf,
    files: Vec<PathBuf>,
    sha256: String,
    dev: u64,
    ino: u64,
    size: u64,
    staged_deps: Vec<StagedDep>,
}

#[cfg(unix)]
impl ImmutablePluginSnapshot {
    fn write_locked_file(path: &Path, bytes: &[u8]) -> Result<(u64, u64, u64), String> {
        use std::io::Write;
        use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};

        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(path)
            .map_err(|e| format!("failed creating snapshot file {}: {e}", path.display()))?;
        f.write_all(bytes)
            .map_err(|e| format!("failed writing snapshot file {}: {e}", path.display()))?;
        f.sync_all()
            .map_err(|e| format!("failed syncing snapshot file {}: {e}", path.display()))?;
        // Lock permissions via open file descriptor (`fchmod`) rather than by path!
        f.set_permissions(std::fs::Permissions::from_mode(0o500))
            .map_err(|e| format!("failed locking snapshot file 0500: {e}"))?;
        let meta = f
            .metadata()
            .map_err(|e| format!("failed fstat snapshot file: {e}"))?;
        Ok((meta.dev(), meta.ino(), meta.len()))
    }

    pub(crate) fn create(
        canonical_so: &Path,
        so_bytes: &[u8],
        sha256: String,
        expected_machine: u16,
        initial_dt_needed: &[String],
    ) -> Result<Self, String> {
        use std::collections::VecDeque;
        use std::os::unix::fs::PermissionsExt;

        let so_basename = canonical_so
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| is_safe_dso_basename(s))
            .unwrap_or("libvoice_plugin_snap.so");

        let uniq = format!(
            "bellbird_vp_snap_{}_{:x}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        );
        let dir = std::env::temp_dir().join(uniq);
        std::fs::create_dir(&dir)
            .map_err(|e| format!("failed to create private snapshot dir: {e}"))?;
        if let Err(e) = std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)) {
            let _ = std::fs::remove_dir(&dir);
            return Err(format!("failed to chmod snapshot dir 0700: {e}"));
        }

        let mut files = Vec::new();
        let cleanup = |paths: &[PathBuf]| {
            for p in paths {
                let _ = std::fs::remove_file(p);
            }
            let _ = std::fs::remove_dir(&dir);
        };

        let so_path = dir.join(so_basename);
        let (dev, ino, size) = match Self::write_locked_file(&so_path, so_bytes) {
            Ok(id) => id,
            Err(e) => {
                cleanup(&files);
                return Err(e);
            }
        };
        files.push(so_path.clone());

        // Stage authorized local sibling `DT_NEEDED` libraries (e.g. `libonnxruntime.so` for
        // `RUNPATH=$ORIGIN` plugins like QNN) preserving exact basenames inside the snapshot dir.
        let mut staged_deps = Vec::new();
        if let Some(src_dir) = canonical_so.parent() {
            let canon_src_dir = match std::fs::canonicalize(src_dir) {
                Ok(p) => p,
                Err(e) => {
                    cleanup(&files);
                    return Err(format!("failed canonicalizing plugin source dir: {e}"));
                }
            };
            let mut seen: HashSet<String> = HashSet::new();
            seen.insert(so_basename.to_string());
            let mut queue: VecDeque<String> = initial_dt_needed.iter().cloned().collect();
            while let Some(dep_name) = queue.pop_front() {
                if !is_safe_dso_basename(&dep_name) {
                    cleanup(&files);
                    return Err(format!(
                        "refusing unsafe DT_NEEDED library name `{dep_name}`"
                    ));
                }
                if !seen.insert(dep_name.clone()) {
                    continue;
                }
                let candidate = src_dir.join(&dep_name);
                if !candidate.exists() {
                    continue; // Standard system library (e.g. libc.so.6, libm.so.6) — resolved by loader.
                }
                if staged_deps.len() >= MAX_STAGED_DEPS {
                    cleanup(&files);
                    return Err(format!(
                        "local sibling DT_NEEDED count exceeds cap {MAX_STAGED_DEPS}"
                    ));
                }
                let canon_dep = match std::fs::canonicalize(&candidate) {
                    Ok(p) => p,
                    Err(e) => {
                        cleanup(&files);
                        return Err(format!("failed canonicalizing sibling dep `{dep_name}`: {e}"));
                    }
                };
                if !canon_dep.starts_with(&canon_src_dir) {
                    cleanup(&files);
                    return Err(format!(
                        "refusing sibling dep `{dep_name}` resolving outside plugin directory"
                    ));
                }
                let dep_meta = match std::fs::metadata(&canon_dep) {
                    Ok(m) if m.is_file() && m.len() > 0 && m.len() <= MAX_ELF_BYTES => m,
                    _ => {
                        cleanup(&files);
                        return Err(format!("invalid sibling dep `{dep_name}`"));
                    }
                };
                let _ = dep_meta;
                let dep_bytes = match std::fs::read(&canon_dep) {
                    Ok(b) => b,
                    Err(e) => {
                        cleanup(&files);
                        return Err(format!("failed reading sibling dep `{dep_name}`: {e}"));
                    }
                };
                let (dep_machine, sub_needed) = match parse_elf64_dynamic_needed_strict(&dep_bytes)
                {
                    Ok(v) => v,
                    Err(e) => {
                        cleanup(&files);
                        return Err(format!("sibling dep `{dep_name}` ELF audit failed: {e}"));
                    }
                };
                if dep_machine != expected_machine {
                    cleanup(&files);
                    return Err(format!(
                        "sibling dep `{dep_name}` ELF machine {dep_machine} != plugin machine {expected_machine}"
                    ));
                }
                let dep_dst = dir.join(&dep_name);
                let (d_dev, d_ino, d_size) = match Self::write_locked_file(&dep_dst, &dep_bytes) {
                    Ok(id) => id,
                    Err(e) => {
                        cleanup(&files);
                        return Err(e);
                    }
                };
                files.push(dep_dst);
                staged_deps.push(StagedDep {
                    name: dep_name,
                    sha256: sha256_hex(&dep_bytes),
                    dev: d_dev,
                    ino: d_ino,
                    size: d_size,
                });
                for sub in sub_needed {
                    if !seen.contains(&sub) {
                        queue.push_back(sub);
                    }
                }
            }
        }

        let canon = match std::fs::canonicalize(&so_path) {
            Ok(p) => p,
            Err(e) => {
                cleanup(&files);
                return Err(format!("failed to canonicalize snapshot .so: {e}"));
            }
        };
        Ok(Self {
            dir,
            so_path: canon,
            files,
            sha256,
            dev,
            ino,
            size,
            staged_deps,
        })
    }
}

#[cfg(unix)]
impl Drop for ImmutablePluginSnapshot {
    fn drop(&mut self) {
        // Directly unlink known basenames inside our 0700 dir without any by-path chmod!
        for f in &self.files {
            let _ = std::fs::remove_file(f);
        }
        let _ = std::fs::remove_dir(&self.dir);
    }
}

#[cfg(unix)]
fn set_nonblocking(fd: i32) -> Result<(), String> {
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if flags < 0 {
        return Err(format!("fcntl(F_GETFL) failed: {}", std::io::Error::last_os_error()));
    }
    if unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } != 0 {
        return Err(format!(
            "fcntl(F_SETFL, O_NONBLOCK) failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok(())
}

#[cfg(unix)]
fn write_all_nonblocking_with_deadline(
    fd: i32,
    payload: &[u8],
    deadline: Instant,
) -> Result<(), String> {
    let mut written = 0usize;
    while written < payload.len() {
        let now = Instant::now();
        if now >= deadline {
            return Err("control pipe write timed out".to_string());
        }
        let rem_ms = (deadline - now).as_millis().clamp(1, 200) as i32;
        let mut pfd = libc::pollfd {
            fd,
            events: libc::POLLOUT,
            revents: 0,
        };
        let prc = unsafe { libc::poll(&mut pfd, 1, rem_ms) };
        if prc < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(format!("control pipe poll failed: {err}"));
        }
        if prc == 0 {
            continue;
        }
        if (pfd.revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL)) != 0 {
            return Err("child closed control pipe before reading auth payload".to_string());
        }
        let rc = unsafe {
            libc::write(
                fd,
                payload[written..].as_ptr() as *const c_void,
                payload.len() - written,
            )
        };
        if rc > 0 {
            written += rc as usize;
        } else if rc < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::WouldBlock
                || err.kind() == std::io::ErrorKind::Interrupted
            {
                continue;
            }
            return Err(format!("control pipe write failed: {err}"));
        } else {
            return Err("control pipe returned 0 bytes written".to_string());
        }
    }
    Ok(())
}

#[cfg(unix)]
fn drain_nonblocking_fd(fd: &mut Option<i32>, dst: &mut Vec<u8>, deadline: Instant) {
    const MAX_CHUNKS_PER_TURN: usize = 8; // 32 KiB per poll tick so continuous output never starves deadline/peer pipe!
    let Some(raw) = *fd else { return };
    let mut buf = [0u8; 4096];
    for _ in 0..MAX_CHUNKS_PER_TURN {
        if Instant::now() >= deadline {
            break;
        }
        let rc = unsafe { libc::read(raw, buf.as_mut_ptr() as *mut c_void, buf.len()) };
        if rc > 0 {
            let n = rc as usize;
            if dst.len() < MAX_PIPE_CAPTURE_BYTES {
                let take = (MAX_PIPE_CAPTURE_BYTES - dst.len()).min(n);
                dst.extend_from_slice(&buf[..take]);
            }
        } else if rc == 0 {
            unsafe { libc::close(raw) };
            *fd = None;
            break;
        } else {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::WouldBlock {
                break;
            }
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            unsafe { libc::close(raw) };
            *fd = None;
            break;
        }
    }
}

#[cfg(unix)]
pub(crate) fn run_isolated_case_subprocess(
    opts: &VerifyOptions,
    snapshot: &ImmutablePluginSnapshot,
    effective_runtime_dir: &Path,
    case_spec: DynamicCaseSpec,
) -> CaseOutcome {
    use std::os::unix::io::IntoRawFd;
    use std::os::unix::process::CommandExt;

    let Ok(exe) = std::env::current_exe() else {
        return CaseOutcome::Fail("cannot resolve current voice-cli executable".to_string());
    };

    let nonce = format!(
        "{:x}_{:x}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    );
    let job = ChildAuthJob {
        case_name: case_spec.name.to_string(),
        nonce: nonce.clone(),
        snapshot_so_path: snapshot.so_path.to_string_lossy().to_string(),
        expected_sha256: snapshot.sha256.clone(),
        expected_dev: snapshot.dev,
        expected_ino: snapshot.ino,
        expected_size: snapshot.size,
        staged_deps: snapshot.staged_deps.clone(),
        runtime_dir: Some(effective_runtime_dir.to_string_lossy().to_string()),
        target_tag: opts.target_tag.clone(),
        model_fp: opts.model_fp,
        case_timeout_ms: opts.case_timeout_ms.clamp(500, 60_000),
        ref_vel: opts.ref_vel.as_ref().map(|p| p.to_string_lossy().to_string()),
        min_cosine: opts.min_cosine,
        min_snr_db: opts.min_snr_db,
    };
    let payload = match job.to_json_bytes() {
        Ok(b) => b,
        Err(e) => return CaseOutcome::Fail(format!("failed serializing child auth job: {e}")),
    };
    if payload.len() > MAX_AUTH_JOB_BYTES {
        return CaseOutcome::Fail(format!(
            "child auth job payload {} bytes exceeds cap {MAX_AUTH_JOB_BYTES}",
            payload.len()
        ));
    }

    // Create private parent->child control pipe; clear FD_CLOEXEC ONLY on the read end,
    // set O_NONBLOCK on write end, and SPAWN BEFORE WRITING so parent can never deadlock!
    let mut fds = [-1i32; 2];
    if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
        return CaseOutcome::Fail("libc::pipe failed".to_string());
    }
    let (rd_fd, wr_fd) = (fds[0], fds[1]);
    unsafe {
        libc::fcntl(wr_fd, libc::F_SETFD, libc::FD_CLOEXEC);
        libc::fcntl(rd_fd, libc::F_SETFD, 0);
    }
    if let Err(e) = set_nonblocking(wr_fd) {
        unsafe {
            libc::close(wr_fd);
            libc::close(rd_fd);
        }
        return CaseOutcome::Fail(e);
    }

    let mut cmd = Command::new(&exe);
    cmd.arg("verify-plugin")
        .arg(&snapshot.so_path)
        .arg("--execute")
        .env(CTRL_FD_ENV, rd_fd.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    unsafe {
        cmd.pre_exec(|| {
            // Isolate child in its own process group so timeout kills the entire subtree.
            if libc::setpgid(0, 0) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            unsafe {
                libc::close(wr_fd);
                libc::close(rd_fd);
            }
            return CaseOutcome::Fail(format!("failed to spawn child: {e}"));
        }
    };
    // Close parent's copy of the read end immediately after spawn.
    unsafe { libc::close(rd_fd) };

    let pid = child.id() as i32;
    let deadline = Instant::now() + Duration::from_millis(opts.case_timeout_ms.clamp(500, 60_000));

    // Deliver control payload non-blockingly under the case deadline, then close write end (EOF).
    let write_res = write_all_nonblocking_with_deadline(wr_fd, &payload, deadline);
    unsafe { libc::close(wr_fd) };
    if let Err(e) = write_res {
        unsafe { libc::kill(-pid, libc::SIGKILL) };
        let _ = child.kill();
        let _ = child.wait();
        return CaseOutcome::Fail(e);
    }

    let mut out_fd = child.stdout.take().map(IntoRawFd::into_raw_fd);
    let mut err_fd = child.stderr.take().map(IntoRawFd::into_raw_fd);
    let nb_res = out_fd
        .map_or(Ok(()), set_nonblocking)
        .and_then(|()| err_fd.map_or(Ok(()), set_nonblocking));
    if let Err(e) = nb_res {
        unsafe { libc::kill(-pid, libc::SIGKILL) };
        if let Some(fd) = out_fd.take() {
            unsafe { libc::close(fd) };
        }
        if let Some(fd) = err_fd.take() {
            unsafe { libc::close(fd) };
        }
        let _ = child.kill();
        let _ = child.wait();
        return CaseOutcome::Fail(format!("failed setting child output pipes non-blocking: {e}"));
    }

    let mut out_bytes = Vec::new();
    let mut err_bytes = Vec::new();
    let mut timed_out = false;
    let mut exit_status: Option<std::process::ExitStatus> = None;
    let mut post_exit_deadline: Option<Instant> = None;

    loop {
        let mut pfds = [
            libc::pollfd {
                fd: out_fd.unwrap_or(-1),
                events: libc::POLLIN,
                revents: 0,
            },
            libc::pollfd {
                fd: err_fd.unwrap_or(-1),
                events: libc::POLLIN,
                revents: 0,
            },
        ];
        let now = Instant::now();
        let active_deadline = match post_exit_deadline {
            Some(pe) => deadline.min(pe),
            None => deadline,
        };
        if out_fd.is_some() || err_fd.is_some() {
            let poll_ms = if now >= active_deadline {
                0
            } else {
                (active_deadline - now).as_millis().clamp(1, 25) as i32
            };
            let _ = unsafe { libc::poll(pfds.as_mut_ptr(), 2, poll_ms) };
            if out_fd.is_some() {
                drain_nonblocking_fd(&mut out_fd, &mut out_bytes, active_deadline);
            }
            if err_fd.is_some() {
                drain_nonblocking_fd(&mut err_fd, &mut err_bytes, active_deadline);
            }
        } else if exit_status.is_none() {
            std::thread::sleep(Duration::from_millis(5));
        }

        if exit_status.is_none() {
            match child.try_wait() {
                Ok(Some(st)) => {
                    exit_status = Some(st);
                    // Kill any lingering grandchildren immediately and bound final drain to 100 ms.
                    unsafe { libc::kill(-pid, libc::SIGKILL) };
                    post_exit_deadline = Some(Instant::now() + Duration::from_millis(100));
                }
                Ok(None) => {
                    if Instant::now() >= deadline {
                        timed_out = true;
                        unsafe { libc::kill(-pid, libc::SIGKILL) };
                        let _ = child.kill();
                        // Close pipe fds BEFORE wait/return so detached grandchildren can NEVER hang parent.
                        if let Some(fd) = out_fd.take() {
                            unsafe { libc::close(fd) };
                        }
                        if let Some(fd) = err_fd.take() {
                            unsafe { libc::close(fd) };
                        }
                        match child.wait() {
                            Ok(st) => exit_status = Some(st),
                            Err(e) => {
                                return CaseOutcome::Fail(format!(
                                    "timed out after {} ms and reap failed: {e}",
                                    opts.case_timeout_ms
                                ));
                            }
                        }
                        break;
                    }
                }
                Err(e) => {
                    unsafe { libc::kill(-pid, libc::SIGKILL) };
                    if let Some(fd) = out_fd.take() {
                        unsafe { libc::close(fd) };
                    }
                    if let Some(fd) = err_fd.take() {
                        unsafe { libc::close(fd) };
                    }
                    let _ = child.kill();
                    let _ = child.wait();
                    return CaseOutcome::Fail(format!("child wait failed: {e}"));
                }
            }
        }

        if exit_status.is_some() {
            let pipes_closed = out_fd.is_none() && err_fd.is_none();
            let grace_expired = post_exit_deadline.is_some_and(|d| Instant::now() >= d);
            if pipes_closed || grace_expired {
                break;
            }
        }
    }

    if let Some(fd) = out_fd.take() {
        unsafe { libc::close(fd) };
    }
    if let Some(fd) = err_fd.take() {
        unsafe { libc::close(fd) };
    }
    unsafe { libc::kill(-pid, libc::SIGKILL) };

    let stdout = String::from_utf8_lossy(&out_bytes).to_string();
    let stderr = String::from_utf8_lossy(&err_bytes).trim().to_string();

    if timed_out {
        return CaseOutcome::Fail(format!(
            "timed out after {} ms (process group killed)",
            opts.case_timeout_ms
        ));
    }
    let Some(status) = exit_status else {
        return CaseOutcome::Fail("child exited without status".to_string());
    };

    let pass_prefix = format!("BELLBIRD_CASE_PASS:{nonce}:{}:", case_spec.name);
    let skip_prefix = format!("BELLBIRD_CASE_SKIP:{nonce}:{}:", case_spec.name);

    match status.code() {
        Some(0) => {
            if let Some(line) = stdout.lines().find(|l| l.starts_with(&pass_prefix)) {
                CaseOutcome::Pass(line[pass_prefix.len()..].trim().to_string())
            } else {
                CaseOutcome::Fail(format!(
                    "child exited 0 without verified completion marker (stdout=`{}`)",
                    stdout.trim()
                ))
            }
        }
        Some(10) => {
            if !case_spec.allow_skip {
                return CaseOutcome::Fail(format!(
                    "mandatory case `{}` attempted to SKIP",
                    case_spec.name
                ));
            }
            if let Some(line) = stdout.lines().find(|l| l.starts_with(&skip_prefix)) {
                CaseOutcome::Skip(line[skip_prefix.len()..].trim().to_string())
            } else {
                CaseOutcome::Fail("child exited 10 without verified skip marker".to_string())
            }
        }
        Some(code) => CaseOutcome::Fail(format!(
            "exit={code}: {}",
            if !stderr.is_empty() {
                stderr
            } else {
                stdout.trim().to_string()
            }
        )),
        None => CaseOutcome::Fail(format!("terminated by signal ({status})")),
    }
}

#[cfg(unix)]
pub(crate) unsafe fn resolve_raw_sym_same_dso<T: Copy>(
    dl: *mut c_void,
    expected_so_path: &Path,
    expected_fbase: &mut Option<*mut c_void>,
    sym: &CStr,
) -> Result<T, String> {
    let ptr = libc::dlsym(dl, sym.as_ptr());
    if ptr.is_null() {
        return Err(format!("missing symbol `{}`", sym.to_string_lossy()));
    }
    let mut dl_info: libc::Dl_info = std::mem::zeroed();
    if libc::dladdr(ptr, &mut dl_info) == 0 || dl_info.dli_fbase.is_null() {
        return Err(format!("dladdr failed for `{}`", sym.to_string_lossy()));
    }
    if let Some(base) = *expected_fbase {
        if dl_info.dli_fbase != base {
            return Err(format!(
                "symbol `{}` resolved outside target DSO (interposed/shadowed)",
                sym.to_string_lossy()
            ));
        }
    } else {
        if dl_info.dli_fname.is_null() {
            return Err(format!(
                "dladdr returned null dli_fname for `{}`",
                sym.to_string_lossy()
            ));
        }
        let fname = CStr::from_ptr(dl_info.dli_fname).to_string_lossy();
        let canon_fname = std::fs::canonicalize(fname.as_ref()).map_err(|e| {
            format!(
                "failed to canonicalize dladdr dli_fname `{fname}` for `{}`: {e}",
                sym.to_string_lossy()
            )
        })?;
        if canon_fname != expected_so_path {
            return Err(format!(
                "symbol `{}` resolved in `{}` instead of pinned snapshot `{}`",
                sym.to_string_lossy(),
                canon_fname.display(),
                expected_so_path.display()
            ));
        }
        *expected_fbase = Some(dl_info.dli_fbase);
    }
    Ok(std::mem::transmute_copy(&ptr))
}

#[cfg(unix)]
pub(crate) fn try_read_authorized_child_job(opts: &VerifyOptions) -> Option<Result<ChildAuthJob, String>> {
    use std::os::unix::fs::MetadataExt;
    use std::os::unix::io::FromRawFd;

    let fd_str = std::env::var(CTRL_FD_ENV).ok()?;
    // Enforce --execute even in child worker path!
    if !opts.execute {
        return Some(Err(
            "refusing internal worker execution without --execute".to_string()
        ));
    }
    let fd: i32 = match fd_str.parse() {
        Ok(v) if v >= 3 => v,
        _ => return Some(Err(format!("invalid {CTRL_FD_ENV} value"))),
    };
    // Verify fd is a real FIFO pipe created by the parent (not an arbitrary file).
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(fd, &mut st) } != 0 || (st.st_mode & libc::S_IFMT) != libc::S_IFIFO {
        return Some(Err("control fd is not a valid Unix pipe".to_string()));
    }
    let mut pipe_file = unsafe { std::fs::File::from_raw_fd(fd) };
    let bytes = read_bounded(&mut pipe_file, MAX_AUTH_JOB_BYTES + 1);
    if bytes.is_empty() || bytes.len() > MAX_AUTH_JOB_BYTES {
        return Some(Err(format!(
            "child auth payload size {} out of bounds (1..={MAX_AUTH_JOB_BYTES})",
            bytes.len()
        )));
    }
    let job = match ChildAuthJob::from_json_bytes(&bytes) {
        Ok(j) => j,
        Err(e) => return Some(Err(format!("malformed child auth payload: {e}"))),
    };

    // Pin exact snapshot path, (dev, ino, size), SHA-256 content hash, and re-run static ELF audit
    // on the exact bytes read before any dlopen!
    let canon_arg = match std::fs::canonicalize(&opts.so_path) {
        Ok(p) => p,
        Err(e) => return Some(Err(format!("failed to canonicalize plugin path: {e}"))),
    };
    if canon_arg.to_string_lossy() != job.snapshot_so_path {
        return Some(Err(
            "plugin path mismatch against authorized snapshot job".to_string(),
        ));
    }
    let meta = match std::fs::metadata(&canon_arg) {
        Ok(m) => m,
        Err(e) => return Some(Err(format!("failed to stat pinned snapshot: {e}"))),
    };
    if !meta.is_file()
        || meta.dev() != job.expected_dev
        || meta.ino() != job.expected_ino
        || meta.len() != job.expected_size
        || meta.len() == 0
        || meta.len() > MAX_ELF_BYTES
    {
        return Some(Err(
            "plugin snapshot identity (dev/ino/size) changed between static audit and child execution"
                .to_string(),
        ));
    }
    let so_bytes = match std::fs::read(&canon_arg) {
        Ok(b) => b,
        Err(e) => return Some(Err(format!("failed to read pinned snapshot: {e}"))),
    };
    if so_bytes.len() as u64 != job.expected_size {
        return Some(Err(
            "plugin snapshot byte length changed during child read".to_string(),
        ));
    }
    if sha256_hex(&so_bytes) != job.expected_sha256 {
        return Some(Err(
            "plugin snapshot SHA-256 mismatch against parent static audit".to_string(),
        ));
    }
    let reaudit = match audit_elf64_bytes(&so_bytes) {
        Ok(a) => a,
        Err(e) => return Some(Err(format!("child static re-audit failed: {e}"))),
    };
    if !reaudit.passed() || !reaudit.host_compatible {
        return Some(Err(
            "plugin failed static ELF audit or host arch check in child".to_string(),
        ));
    }
    // Verify every staged sibling `$ORIGIN` dependency's (dev, ino, size) & SHA-256 before dlopen!
    if let Some(snap_dir) = canon_arg.parent() {
        for dep in &job.staged_deps {
            if !is_safe_dso_basename(&dep.name) {
                return Some(Err(format!("unsafe staged_dep name `{}`", dep.name)));
            }
            let dep_path = snap_dir.join(&dep.name);
            let dep_meta = match std::fs::symlink_metadata(&dep_path) {
                Ok(m) if m.file_type().is_file() => m,
                _ => {
                    return Some(Err(format!(
                        "missing or symlink staged_dep `{}` in snapshot dir",
                        dep.name
                    )));
                }
            };
            if dep_meta.dev() != dep.dev || dep_meta.ino() != dep.ino || dep_meta.len() != dep.size
            {
                return Some(Err(format!(
                    "staged_dep `{}` identity changed before child dlopen",
                    dep.name
                )));
            }
            let dep_bytes = match std::fs::read(&dep_path) {
                Ok(b) => b,
                Err(e) => {
                    return Some(Err(format!("failed reading staged_dep `{}`: {e}", dep.name)))
                }
            };
            if sha256_hex(&dep_bytes) != dep.sha256 {
                return Some(Err(format!(
                    "staged_dep `{}` SHA-256 mismatch before child dlopen",
                    dep.name
                )));
            }
        }
    }
    Some(Ok(job))
}

#[cfg(not(unix))]
pub(crate) fn try_read_authorized_child_job(
    _opts: &VerifyOptions,
) -> Option<Result<ChildAuthJob, String>> {
    None
}
