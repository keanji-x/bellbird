//! 64-byte shared, naturally aligned flight recorder mmap.
//!
//! Layout (all fields naturally aligned, lock-free atomic access, zero seqlocks):
//! - `0..8`:   legacy `AtomicU64` = `(stage_count << 8) | phase` (strictly preserved!)
//! - `8..12`:  `magic` (`0x4242_4652` = "BBFR")
//! - `12..16`: `meta` = `version(u8) | len(u8)<<8 | graphs_opened(u8)<<16 | graphs_expected(u8)<<24`
//! - `16..24`: `boot_id` (`u64`, monotonic/random per install)
//! - `24..32`: `active_event` = `backend(u8) | subgraph(u8)<<8 | step(u8)<<16 | adapter_dispatch(u8)<<24 | seq(u32)<<32`
//! - `32..40`: `last_failure_event` (same packed format; updated on failure, never cleared on IDLE)
//! - `40..44`: `accel_status` (`i32`)
//! - `44..48`: `vendor_status` (`i32`)
//! - `48..52`: `delegated_nodes` (`u32`, `u32::MAX` = unknown)
//! - `52..56`: `total_nodes` (`u32`, `u32::MAX` = unknown)
//! - `56..60`: `probe_attempted_bits` (`u32`)
//! - `60..64`: `probe_success_bits` (`u32`)
//!
//! No signal handler, fsync, allocation, or file I/O on stage or plugin checkpoint updates.
use memmap2::MmapMut;
use std::sync::{
    atomic::{AtomicI32, AtomicU32, AtomicU64, Ordering},
    Mutex, OnceLock,
};
use voice_hal::plugin_abi::{RawVoiceAccelDiagEvent, VOICE_ACCEL_DIAG_EXT_VERSION, VOICE_ACCEL_DIAG_UNKNOWN_COUNT};

pub const FLIGHT_LEN: usize = 64;
pub const FLIGHT_MAGIC: u32 = 0x4242_4652;
pub const FLIGHT_VERSION: u8 = 2;
pub const FLIGHT_WIRE_LEN: usize = 13;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Idle,
    InitPlugin,
    OpenP0,
    OpenP1,
    OpenRes,
    OpenDit,
    OpenEnc,
    AnchorInit,
    RunPrefill,
    RunLm,
    RunDit,
    RunVae,
    OpenMingDit,
    OpenMingWave,
    OpenMingPrefill,
    OpenMingDecode,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Subgraph {
    None = 0,
    VoxP0 = 1,
    VoxP1 = 2,
    VoxRes = 3,
    VoxDit = 4,
    VoxEnc = 5,
    MingDit = 10,
    MingFeedback = 11,
    MingWave0 = 12,
    MingWave1 = 13,
    MingWave2 = 14,
    MingWave3 = 15,
    MingWave4 = 16,
    MingWave5 = 17,
    MingPrefill0 = 18,
    MingPrefill1 = 19,
    MingPrefill2 = 20,
    MingPrefill3 = 21,
    MingPrefill4 = 22,
    MingPrefill5 = 23,
    MingDecode0 = 24,
    MingDecode1 = 25,
    MingDecode2 = 26,
    MingDecode3 = 27,
    MingDecode4 = 28,
    MingDecode5 = 29,
}

impl Subgraph {
    pub fn ming_wave(idx: usize) -> Self {
        match idx {
            0 => Self::MingWave0,
            1 => Self::MingWave1,
            2 => Self::MingWave2,
            3 => Self::MingWave3,
            4 => Self::MingWave4,
            5 => Self::MingWave5,
            _ => Self::None,
        }
    }

    pub fn ming_prefill(idx: usize) -> Self {
        match idx {
            0 => Self::MingPrefill0,
            1 => Self::MingPrefill1,
            2 => Self::MingPrefill2,
            3 => Self::MingPrefill3,
            4 => Self::MingPrefill4,
            5 => Self::MingPrefill5,
            _ => Self::None,
        }
    }

    pub fn ming_decode(idx: usize) -> Self {
        match idx {
            0 => Self::MingDecode0,
            1 => Self::MingDecode1,
            2 => Self::MingDecode2,
            3 => Self::MingDecode3,
            4 => Self::MingDecode4,
            5 => Self::MingDecode5,
            _ => Self::None,
        }
    }

    pub fn from_id(id: &str) -> Self {
        let normalized = id
            .strip_prefix("voxcpm2.")
            .or_else(|| id.strip_prefix("voxcpm15."))
            .unwrap_or(id);
        match normalized {
            "base_lm.p0" | "base_lm.p0.b4" => Self::VoxP0,
            "base_lm.p1" | "base_lm.p1.b4" => Self::VoxP1,
            "res_lm" | "res_lm.b4" => Self::VoxRes,
            "locdit" | "locdit.b1" | "locdit.b4" => Self::VoxDit,
            "locenc" | "locenc.b1" | "locenc.b4" => Self::VoxEnc,
            "ming.dit" => Self::MingDit,
            "ming.feedback" => Self::MingFeedback,
            _ => {
                if let Some(rest) = normalized.strip_prefix("ming.wave") {
                    rest.parse::<usize>().ok().map_or(Self::None, Self::ming_wave)
                } else if let Some(rest) = normalized.strip_prefix("ming.prefill") {
                    rest.parse::<usize>().ok().map_or(Self::None, Self::ming_prefill)
                } else if let Some(rest) = normalized.strip_prefix("ming.dec") {
                    rest.parse::<usize>().ok().map_or(Self::None, Self::ming_decode)
                } else {
                    Self::None
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlightSnapshot {
    pub version: u8,
    pub legacy_word: u64,
    pub boot_id: u64,
    pub active_event: u64,
    pub last_failure_event: u64,
    pub accel_status: i32,
    pub vendor_status: i32,
    pub delegated_nodes: u32,
    pub total_nodes: u32,
    pub probe_attempted_bits: u32,
    pub probe_success_bits: u32,
    pub meta_word: u32,
    pub probe_info: u8,
}

impl FlightSnapshot {
    pub fn encode(&self, out: &mut [i64]) -> usize {
        if out.len() < FLIGHT_WIRE_LEN {
            return 0;
        }
        out[0] = self.version as i64;
        out[1] = self.legacy_word as i64;
        out[2] = self.boot_id as i64;
        out[3] = self.active_event as i64;
        out[4] = self.last_failure_event as i64;
        out[5] = self.accel_status as i64;
        out[6] = self.vendor_status as i64;
        out[7] = if self.delegated_nodes == VOICE_ACCEL_DIAG_UNKNOWN_COUNT {
            -1
        } else {
            self.delegated_nodes as i64
        };
        out[8] = if self.total_nodes == VOICE_ACCEL_DIAG_UNKNOWN_COUNT {
            -1
        } else {
            self.total_nodes as i64
        };
        out[9] = self.probe_attempted_bits as i64;
        out[10] = self.probe_success_bits as i64;
        out[11] = self.meta_word as i64;
        out[12] = self.probe_info as i64;
        FLIGHT_WIRE_LEN
    }
}

#[repr(C)]
struct FlightPage {
    legacy_word: AtomicU64,          // 0..8
    magic: AtomicU32,                // 8..12
    meta: AtomicU32,                 // 12..16
    boot_id: AtomicU64,              // 16..24
    active_event: AtomicU64,         // 24..32
    last_failure_event: AtomicU64,   // 32..40
    accel_status: AtomicI32,         // 40..44
    vendor_status: AtomicI32,        // 44..48
    delegated_nodes: AtomicU32,      // 48..52
    total_nodes: AtomicU32,          // 52..56
    probe_attempted_bits: AtomicU32, // 56..60
    probe_success_bits: AtomicU32,   // 60..64
}

const _: () = {
    assert!(core::mem::size_of::<FlightPage>() == FLIGHT_LEN);
    assert!(core::mem::offset_of!(FlightPage, legacy_word) == 0);
    assert!(core::mem::offset_of!(FlightPage, magic) == 8);
    assert!(core::mem::offset_of!(FlightPage, meta) == 12);
    assert!(core::mem::offset_of!(FlightPage, boot_id) == 16);
    assert!(core::mem::offset_of!(FlightPage, active_event) == 24);
    assert!(core::mem::offset_of!(FlightPage, last_failure_event) == 32);
    assert!(core::mem::offset_of!(FlightPage, accel_status) == 40);
    assert!(core::mem::offset_of!(FlightPage, vendor_status) == 44);
    assert!(core::mem::offset_of!(FlightPage, delegated_nodes) == 48);
    assert!(core::mem::offset_of!(FlightPage, total_nodes) == 52);
    assert!(core::mem::offset_of!(FlightPage, probe_attempted_bits) == 56);
    assert!(core::mem::offset_of!(FlightPage, probe_success_bits) == 60);
};

static PAGE: OnceLock<MmapMut> = OnceLock::new();
static PREVIOUS: OnceLock<FlightSnapshot> = OnceLock::new();
static INSTALL_LOCK: Mutex<()> = Mutex::new(());
static EVENT_SEQ: AtomicU32 = AtomicU32::new(0);
// Sticky probe state (dispatch_present | selected_adapter<<2) kept independent of open/run events.
static PROBE_INFO: AtomicU32 = AtomicU32::new(0);

// Thread-local subgraph scope prevents concurrent threads from clobbering each other's subgraph tag.
thread_local! {
    static THREAD_SUBGRAPH: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

fn page_ref(page: &MmapMut) -> &FlightPage {
    debug_assert!(page.len() >= FLIGHT_LEN);
    // SAFETY: mmap is page aligned, >= 64 bytes long, and exclusively accessed via atomics
    // for the lifetime of this process. The file is private and never truncated live.
    unsafe { &*page.as_ptr().cast::<FlightPage>() }
}

fn word(page: &MmapMut) -> &AtomicU64 {
    &page_ref(page).legacy_word
}

#[cfg(test)]
fn reset(slot: &AtomicU64) -> u64 {
    slot.fetch_and(!255, Ordering::Relaxed)
}

fn pack_meta(version: u8, len: u8, opened: u8, expected: u8) -> u32 {
    (version as u32) | ((len as u32) << 8) | ((opened as u32) << 16) | ((expected as u32) << 24)
}

fn pack_adapter_dispatch(dispatch_present: u8, selected_adapter: u8) -> u8 {
    (dispatch_present & 0x03) | ((selected_adapter & 0x3F) << 2)
}

fn pack_event(backend: u8, subgraph: u8, step: u8, adapter_dispatch: u8, seq: u32) -> u64 {
    (backend as u64)
        | ((subgraph as u64) << 8)
        | ((step as u64) << 16)
        | ((adapter_dispatch as u64) << 24)
        | ((seq as u64) << 32)
}

fn parse_previous_bytes(buf: &[u8]) -> FlightSnapshot {
    if buf.len() < 8 {
        return FlightSnapshot {
            delegated_nodes: VOICE_ACCEL_DIAG_UNKNOWN_COUNT,
            total_nodes: VOICE_ACCEL_DIAG_UNKNOWN_COUNT,
            ..Default::default()
        };
    }
    let legacy_word = u64::from_le_bytes(buf[0..8].try_into().unwrap());
    if buf.len() < FLIGHT_LEN {
        return FlightSnapshot {
            version: 0,
            legacy_word,
            delegated_nodes: VOICE_ACCEL_DIAG_UNKNOWN_COUNT,
            total_nodes: VOICE_ACCEL_DIAG_UNKNOWN_COUNT,
            ..Default::default()
        };
    }
    let magic = u32::from_le_bytes(buf[8..12].try_into().unwrap());
    let meta_word = u32::from_le_bytes(buf[12..16].try_into().unwrap());
    let ver = (meta_word & 0xFF) as u8;
    let len = ((meta_word >> 8) & 0xFF) as u8;
    // Support both v1 (64B) and v2 (64B with dedicated probe_info in meta byte 0 high nibble?
    // Keep v1 magic/len check backward-compatible; v2 writes PROBE_INFO in active_event/wire[12]).
    if magic != FLIGHT_MAGIC || (ver != 1 && ver != FLIGHT_VERSION) || len as usize != FLIGHT_LEN {
        // Legacy 8B payload or corrupted extension tail: preserve ONLY legacy 8B word.
        return FlightSnapshot {
            version: 0,
            legacy_word,
            delegated_nodes: VOICE_ACCEL_DIAG_UNKNOWN_COUNT,
            total_nodes: VOICE_ACCEL_DIAG_UNKNOWN_COUNT,
            ..Default::default()
        };
    }
    let active_event = u64::from_le_bytes(buf[24..32].try_into().unwrap());
    FlightSnapshot {
        version: ver,
        legacy_word,
        boot_id: u64::from_le_bytes(buf[16..24].try_into().unwrap()),
        active_event,
        last_failure_event: u64::from_le_bytes(buf[32..40].try_into().unwrap()),
        accel_status: i32::from_le_bytes(buf[40..44].try_into().unwrap()),
        vendor_status: i32::from_le_bytes(buf[44..48].try_into().unwrap()),
        delegated_nodes: u32::from_le_bytes(buf[48..52].try_into().unwrap()),
        total_nodes: u32::from_le_bytes(buf[52..56].try_into().unwrap()),
        probe_attempted_bits: u32::from_le_bytes(buf[56..60].try_into().unwrap()),
        probe_success_bits: u32::from_le_bytes(buf[60..64].try_into().unwrap()),
        meta_word,
        probe_info: ((active_event >> 24) & 0xFF) as u8,
    }
}

fn read_live_snapshot(fp: &FlightPage) -> FlightSnapshot {
    let meta_word = fp.meta.load(Ordering::Relaxed);
    FlightSnapshot {
        version: (meta_word & 0xFF) as u8,
        legacy_word: fp.legacy_word.load(Ordering::Relaxed),
        boot_id: fp.boot_id.load(Ordering::Relaxed),
        active_event: fp.active_event.load(Ordering::Relaxed),
        last_failure_event: fp.last_failure_event.load(Ordering::Relaxed),
        accel_status: fp.accel_status.load(Ordering::Relaxed),
        vendor_status: fp.vendor_status.load(Ordering::Relaxed),
        delegated_nodes: fp.delegated_nodes.load(Ordering::Relaxed),
        total_nodes: fp.total_nodes.load(Ordering::Relaxed),
        probe_attempted_bits: fp.probe_attempted_bits.load(Ordering::Relaxed),
        probe_success_bits: fp.probe_success_bits.load(Ordering::Relaxed),
        meta_word,
        probe_info: (PROBE_INFO.load(Ordering::Relaxed) & 0xFF) as u8,
    }
}

fn init_flight_header(fp: &FlightPage, prev_legacy: u64, boot_id: u64) {
    let saved_count = prev_legacy & !255;
    fp.legacy_word.store(saved_count, Ordering::Relaxed);
    fp.magic.store(FLIGHT_MAGIC, Ordering::Relaxed);
    fp.meta
        .store(pack_meta(FLIGHT_VERSION, FLIGHT_LEN as u8, 0, 0), Ordering::Relaxed);
    fp.boot_id.store(boot_id, Ordering::Relaxed);
    fp.active_event.store(0, Ordering::Relaxed);
    fp.last_failure_event.store(0, Ordering::Relaxed);
    fp.accel_status.store(0, Ordering::Relaxed);
    fp.vendor_status.store(0, Ordering::Relaxed);
    fp.delegated_nodes
        .store(VOICE_ACCEL_DIAG_UNKNOWN_COUNT, Ordering::Relaxed);
    fp.total_nodes
        .store(VOICE_ACCEL_DIAG_UNKNOWN_COUNT, Ordering::Relaxed);
    fp.probe_attempted_bits.store(0, Ordering::Relaxed);
    fp.probe_success_bits.store(0, Ordering::Relaxed);
}

fn generate_boot_id() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u64, |d| d.as_nanos() as u64);
    let pid = std::process::id() as u64;
    // Mix wall time and pid; pure non-PII ephemeral run identifier.
    let mut x = ns ^ (pid.rotate_left(32));
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn read_existing_file_bytes(file: &std::fs::File) -> Vec<u8> {
    use std::io::{Read, Seek, SeekFrom};
    let Ok(meta) = file.metadata() else {
        return Vec::new();
    };
    let to_read = (meta.len() as usize).min(FLIGHT_LEN);
    if to_read == 0 {
        return Vec::new();
    }
    let Ok(mut dup) = file.try_clone() else {
        return Vec::new();
    };
    if dup.seek(SeekFrom::Start(0)).is_err() {
        return Vec::new();
    }
    let mut buf = vec![0u8; to_read];
    match dup.read_exact(&mut buf) {
        Ok(()) => buf,
        Err(_) => Vec::new(),
    }
}

/// Pure-numeric, allocation-free, lock-free, non-unwinding callback registered with plugins.
unsafe extern "C" fn plugin_diag_sink(event: *const RawVoiceAccelDiagEvent) {
    if event.is_null() {
        return;
    }
    let Some(page) = PAGE.get() else {
        return;
    };
    let ev = &*event;
    if ev.version != VOICE_ACCEL_DIAG_EXT_VERSION {
        return;
    }
    let fp = page_ref(page);
    let subgraph = THREAD_SUBGRAPH.with(|c| c.get());
    let seq = EVENT_SEQ.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
    let incoming_info = pack_adapter_dispatch(ev.dispatch_present, ev.selected_adapter);
    // Preserve sticky probe dispatch/adapter info independently of later open/run/destroy events.
    if ev.step == 1 {
        // VOICE_ACCEL_DIAG_STEP_PROBE
        let prev = PROBE_INFO.load(Ordering::Relaxed) as u8;
        let merged_dispatch = if ev.dispatch_present != 0 { ev.dispatch_present } else { prev & 0x03 };
        let merged_adapter = if ev.selected_adapter != 0 { ev.selected_adapter } else { (prev >> 2) & 0x3F };
        PROBE_INFO.store(pack_adapter_dispatch(merged_dispatch, merged_adapter) as u32, Ordering::Relaxed);
    }
    let effective_info = if incoming_info != 0 {
        incoming_info
    } else {
        (PROBE_INFO.load(Ordering::Relaxed) & 0xFF) as u8
    };
    let packed = pack_event(ev.backend, subgraph, ev.step, effective_info, seq);
    fp.active_event.store(packed, Ordering::Relaxed);
    if ev.is_failure != 0 {
        fp.last_failure_event.store(packed, Ordering::Relaxed);
        fp.accel_status.store(ev.accel_status, Ordering::Relaxed);
        fp.vendor_status.store(ev.vendor_status, Ordering::Relaxed);
    } else if ev.accel_status != 0 || ev.vendor_status != 0 {
        fp.accel_status.store(ev.accel_status, Ordering::Relaxed);
        fp.vendor_status.store(ev.vendor_status, Ordering::Relaxed);
    }
    // Reset delegation counters at the start of each new subgraph manifest verify so stale counts
    // never bleed across subgraphs.
    if ev.step == 2 {
        // VOICE_ACCEL_DIAG_STEP_MANIFEST_VERIFY
        fp.delegated_nodes.store(VOICE_ACCEL_DIAG_UNKNOWN_COUNT, Ordering::Relaxed);
        fp.total_nodes.store(VOICE_ACCEL_DIAG_UNKNOWN_COUNT, Ordering::Relaxed);
    }
    if ev.total_nodes != VOICE_ACCEL_DIAG_UNKNOWN_COUNT {
        fp.total_nodes.store(ev.total_nodes, Ordering::Relaxed);
    }
    if ev.delegated_nodes != VOICE_ACCEL_DIAG_UNKNOWN_COUNT {
        fp.delegated_nodes.store(ev.delegated_nodes, Ordering::Relaxed);
    }
    if ev.probe_attempted_bits != 0 {
        fp.probe_attempted_bits
            .fetch_or(ev.probe_attempted_bits, Ordering::Relaxed);
    }
    if ev.probe_success_bits != 0 {
        fp.probe_success_bits
            .fetch_or(ev.probe_success_bits, Ordering::Relaxed);
    }
}

#[cfg(unix)]
pub fn install(file: &std::fs::File) -> Option<u64> {
    install_with_boot_id(file, 0)
}

#[cfg(unix)]
pub fn install_with_boot_id(file: &std::fs::File, boot_id: u64) -> Option<u64> {
    let _guard = INSTALL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Atomic once-only check BEFORE reading or resizing the file.
    if PAGE.get().is_some() {
        return None;
    }
    let existing = read_existing_file_bytes(file);
    let prev = parse_previous_bytes(&existing);
    if file.set_len(FLIGHT_LEN as u64).is_err() {
        return None;
    }
    // SAFETY: private noBackupFilesDir file, one process, serialized by INSTALL_LOCK.
    let page = unsafe { MmapMut::map_mut(file).ok()? };
    let effective_boot_id = if boot_id != 0 { boot_id } else { generate_boot_id() };
    PROBE_INFO.store(0, Ordering::Relaxed);
    init_flight_header(page_ref(&page), prev.legacy_word, effective_boot_id);
    if PAGE.set(page).is_err() {
        return None;
    }
    let _ = PREVIOUS.set(prev);
    voice_hal::plugin_abi::register_diag_sink(plugin_diag_sink);
    Some(prev.legacy_word)
}

pub fn encode_flight_recorder(previous: bool, out: &mut [i64]) -> usize {
    if previous {
        PREVIOUS.get().map_or(0, |snap| snap.encode(out))
    } else {
        PAGE.get()
            .map_or(0, |page| read_live_snapshot(page_ref(page)).encode(out))
    }
}

pub fn set_graphs_progress(opened: u8, expected: u8) {
    let Some(page) = PAGE.get() else {
        return;
    };
    let fp = page_ref(page);
    let meta = pack_meta(FLIGHT_VERSION, FLIGHT_LEN as u8, opened, expected);
    fp.meta.store(meta, Ordering::Relaxed);
}

pub struct SubgraphGuard(u8);

pub fn enter_subgraph(subgraph: Subgraph) -> SubgraphGuard {
    let prev = THREAD_SUBGRAPH.with(|c| c.replace(subgraph as u8));
    if let Some(page) = PAGE.get() {
        let fp = page_ref(page);
        let cur_active = fp.active_event.load(Ordering::Relaxed);
        let backend = (cur_active & 0xFF) as u8;
        let sticky_info = (PROBE_INFO.load(Ordering::Relaxed) & 0xFF) as u8;
        let seq = EVENT_SEQ.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        let packed = pack_event(backend, subgraph as u8, 0, sticky_info, seq);
        fp.active_event.store(packed, Ordering::Relaxed);
    }
    SubgraphGuard(prev)
}

/// Reset per-subgraph delegation counters immediately when entering a new `open_subgraph` scope
/// (never during `run` or `destroy`, so live metrics stay intact).
pub fn reset_subgraph_delegation() {
    if let Some(page) = PAGE.get() {
        let fp = page_ref(page);
        fp.delegated_nodes
            .store(VOICE_ACCEL_DIAG_UNKNOWN_COUNT, Ordering::Relaxed);
        fp.total_nodes
            .store(VOICE_ACCEL_DIAG_UNKNOWN_COUNT, Ordering::Relaxed);
    }
}

impl Drop for SubgraphGuard {
    fn drop(&mut self) {
        THREAD_SUBGRAPH.with(|c| c.set(self.0));
    }
}

// AR and VAE overlap. Track live scopes so leaving VAE restores a still-running
// AR phase, never a stale phase that has already completed on the other thread.
#[derive(Default)]
struct Active {
    seq: u64,
    slots: [(u64, u8); 8],
}
impl Active {
    fn update(&mut self, slot: &AtomicU64, idx: usize, code: u8) {
        self.seq += 1;
        self.slots[idx] = if code == 0 { (0, 0) } else { (self.seq, code) };
        let last = self.slots.iter().max().unwrap().1;
        let count = slot.load(Ordering::Relaxed) >> 8;
        slot.store(
            (count.wrapping_add(1) << 8) | last as u64,
            Ordering::Relaxed,
        );
    }
}
static ACTIVE: Mutex<Active> = Mutex::new(Active {
    seq: 0,
    slots: [(0, 0); 8],
});
pub struct Guard(Option<usize>);
pub fn enter(phase: Phase) -> Guard {
    let Some(page) = PAGE.get() else {
        return Guard(None);
    };
    let mut active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
    let idx = active.slots.iter().position(|x| x.0 == 0);
    if let Some(i) = idx {
        active.update(word(page), i, phase as u8);
    }
    Guard(idx)
}
impl Drop for Guard {
    fn drop(&mut self) {
        if let Some(i) = self.0 {
            ACTIVE.lock().unwrap_or_else(|e| e.into_inner()).update(
                word(PAGE.get().unwrap()),
                i,
                Phase::Idle as u8,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn stage_survives_unmap_and_is_consumed_once() {
        let path = std::env::temp_dir().join(format!("bb-stage-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let file = std::fs::File::create_new(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        file.set_len(FLIGHT_LEN as u64).unwrap();
        {
            let page = unsafe { MmapMut::map_mut(&file).unwrap() };
            Active::default().update(word(&page), 0, Phase::OpenRes as u8);
        }
        let next = unsafe { MmapMut::map_mut(&file).unwrap() };
        assert_eq!(next.len(), FLIGHT_LEN);
        assert_eq!(reset(word(&next)), 256 + Phase::OpenRes as u64);
        assert_eq!(reset(word(&next)), 256);
    }

    #[cfg(unix)]
    #[test]
    fn upgrade_reads_legacy_8b_file_before_resize() {
        let path = std::env::temp_dir().join(format!("bb-upgrade-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let legacy_word = 9u64 * 256 + Phase::OpenMingDit as u64;
        std::fs::write(&path, legacy_word.to_le_bytes()).unwrap();
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        let existing = read_existing_file_bytes(&file);
        let prev = parse_previous_bytes(&existing);
        assert_eq!(prev.version, 0);
        assert_eq!(prev.legacy_word, legacy_word);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn upgrade_from_legacy_8b_preserves_phase_and_count() {
        let legacy_word = 9u64 * 256 + Phase::OpenMingDit as u64;
        let bytes = legacy_word.to_le_bytes();
        let snap = parse_previous_bytes(&bytes);
        assert_eq!(snap.version, 0);
        assert_eq!(snap.legacy_word, legacy_word);
        assert_eq!(snap.delegated_nodes, VOICE_ACCEL_DIAG_UNKNOWN_COUNT);
        assert_eq!(snap.total_nodes, VOICE_ACCEL_DIAG_UNKNOWN_COUNT);
        assert_eq!(snap.last_failure_event, 0);
    }

    #[test]
    fn corrupted_64b_extension_keeps_legacy_8b_and_drops_garbage() {
        let legacy_word = 7u64 * 256 + Phase::OpenDit as u64;
        let mut buf = [0xAAu8; FLIGHT_LEN];
        buf[0..8].copy_from_slice(&legacy_word.to_le_bytes());
        let snap = parse_previous_bytes(&buf);
        assert_eq!(snap.version, 0);
        assert_eq!(snap.legacy_word, legacy_word);
        assert_eq!(snap.active_event, 0);
        assert_eq!(snap.last_failure_event, 0);
        assert_eq!(snap.probe_attempted_bits, 0);
        assert_eq!(snap.delegated_nodes, VOICE_ACCEL_DIAG_UNKNOWN_COUNT);
    }

    #[test]
    fn round_trip_64b_flight_snapshot_and_wire_encoding() {
        let mut buf = [0u8; FLIGHT_LEN];
        let legacy_word = 12u64 * 256 + Phase::OpenMingWave as u64;
        buf[0..8].copy_from_slice(&legacy_word.to_le_bytes());
        buf[8..12].copy_from_slice(&FLIGHT_MAGIC.to_le_bytes());
        buf[12..16].copy_from_slice(&pack_meta(FLIGHT_VERSION, FLIGHT_LEN as u8, 5, 20).to_le_bytes());
        buf[16..24].copy_from_slice(&0x1234_5678_9abc_def0u64.to_le_bytes());
        let ev = pack_event(2, Subgraph::MingWave2 as u8, 9, pack_adapter_dispatch(2, 1), 42);
        buf[24..32].copy_from_slice(&ev.to_le_bytes());
        buf[32..40].copy_from_slice(&ev.to_le_bytes());
        buf[40..44].copy_from_slice(&(-4i32).to_le_bytes());
        buf[44..48].copy_from_slice(&(16i32).to_le_bytes());
        buf[48..52].copy_from_slice(&120u32.to_le_bytes());
        buf[52..56].copy_from_slice(&128u32.to_le_bytes());
        buf[56..60].copy_from_slice(&0x07u32.to_le_bytes());
        buf[60..64].copy_from_slice(&0x05u32.to_le_bytes());

        let snap = parse_previous_bytes(&buf);
        assert_eq!(snap.version, FLIGHT_VERSION);
        assert_eq!(snap.legacy_word, legacy_word);
        assert_eq!(snap.boot_id, 0x1234_5678_9abc_def0u64);
        assert_eq!(snap.active_event, ev);
        assert_eq!(snap.last_failure_event, ev);
        assert_eq!(snap.accel_status, -4);
        assert_eq!(snap.vendor_status, 16);
        assert_eq!(snap.delegated_nodes, 120);
        assert_eq!(snap.total_nodes, 128);
        assert_eq!(snap.probe_attempted_bits, 0x07);
        assert_eq!(snap.probe_success_bits, 0x05);

        let mut wire = [0i64; FLIGHT_WIRE_LEN];
        assert_eq!(snap.encode(&mut wire[..4]), 0);
        assert_eq!(snap.encode(&mut wire), FLIGHT_WIRE_LEN);
        assert_eq!(wire[5], -4);
        assert_eq!(wire[6], 16);
        assert_eq!(wire[7], 120);
        assert_eq!(wire[8], 128);
        assert_eq!(wire[9], 0x07);
        assert_eq!(wire[10], 0x05);
    }

    #[test]
    fn overlapping_stages_and_restart() {
        let w = AtomicU64::new(0);
        let mut a = Active::default();
        for (i, p) in [
            (0, Phase::RunLm),
            (1, Phase::RunVae),
            (0, Phase::RunDit),
            (0, Phase::Idle),
        ] {
            a.update(&w, i, p as u8);
        }
        assert_eq!(reset(&w), 4 * 256 + 11);
        assert_eq!(reset(&w), 4 * 256);
        a.update(&w, 1, 0);
        assert_eq!(reset(&w), 5 * 256);
    }

    #[test]
    fn phase_and_subgraph_discriminants_match_kotlin_contract() {
        assert_eq!(Phase::Idle as u8, 0);
        assert_eq!(Phase::OpenEnc as u8, 6);
        assert_eq!(Phase::RunVae as u8, 11);
        assert_eq!(Phase::OpenMingDit as u8, 12);
        assert_eq!(Phase::OpenMingWave as u8, 13);
        assert_eq!(Phase::OpenMingPrefill as u8, 14);
        assert_eq!(Phase::OpenMingDecode as u8, 15);
        assert_eq!(Subgraph::MingDit as u8, 10);
        assert_eq!(Subgraph::MingFeedback as u8, 11);
        assert_eq!(Subgraph::ming_wave(0) as u8, 12);
        assert_eq!(Subgraph::ming_wave(5) as u8, 17);
        assert_eq!(Subgraph::ming_prefill(0) as u8, 18);
        assert_eq!(Subgraph::ming_prefill(5) as u8, 23);
        assert_eq!(Subgraph::ming_decode(0) as u8, 24);
        assert_eq!(Subgraph::ming_decode(5) as u8, 29);
        assert_eq!(Subgraph::from_id("ming.dit"), Subgraph::MingDit);
        assert_eq!(Subgraph::from_id("ming.feedback"), Subgraph::MingFeedback);
        assert_eq!(Subgraph::from_id("ming.wave3"), Subgraph::MingWave3);
        assert_eq!(Subgraph::from_id("ming.prefill4"), Subgraph::MingPrefill4);
        assert_eq!(Subgraph::from_id("ming.dec5"), Subgraph::MingDecode5);
        assert_eq!(Subgraph::from_id("locdit"), Subgraph::VoxDit);
        assert_eq!(Subgraph::from_id("locenc"), Subgraph::VoxEnc);
        assert_eq!(Subgraph::from_id("locdit.b1"), Subgraph::VoxDit);
        assert_eq!(Subgraph::from_id("locenc.b1"), Subgraph::VoxEnc);
        assert_eq!(Subgraph::from_id("locdit.b4"), Subgraph::VoxDit);
        assert_eq!(Subgraph::from_id("locenc.b4"), Subgraph::VoxEnc);
        assert_eq!(Subgraph::from_id("base_lm.p0"), Subgraph::VoxP0);
        assert_eq!(Subgraph::from_id("base_lm.p1"), Subgraph::VoxP1);
        assert_eq!(Subgraph::from_id("res_lm"), Subgraph::VoxRes);
        assert_eq!(Subgraph::from_id("voxcpm2.base_lm.p0"), Subgraph::VoxP0);
        assert_eq!(Subgraph::from_id("voxcpm2.base_lm.p1"), Subgraph::VoxP1);
        assert_eq!(Subgraph::from_id("voxcpm2.res_lm"), Subgraph::VoxRes);
        assert_eq!(Subgraph::from_id("voxcpm2.base_lm.p0.b4"), Subgraph::VoxP0);
        assert_eq!(Subgraph::from_id("voxcpm2.base_lm.p1.b4"), Subgraph::VoxP1);
        assert_eq!(Subgraph::from_id("voxcpm2.res_lm.b4"), Subgraph::VoxRes);
        assert_eq!(Subgraph::from_id("voxcpm2.locdit.b1"), Subgraph::VoxDit);
        assert_eq!(Subgraph::from_id("voxcpm2.locenc.b1"), Subgraph::VoxEnc);
        assert_eq!(Subgraph::from_id("voxcpm15.locdit.b1"), Subgraph::VoxDit);
        assert_eq!(Subgraph::from_id("voxcpm15.locenc.b1"), Subgraph::VoxEnc);
        assert_eq!(Subgraph::from_id("unknown"), Subgraph::None);
    }
}
