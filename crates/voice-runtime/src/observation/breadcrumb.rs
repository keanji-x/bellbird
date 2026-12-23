//! One shared, naturally aligned word. No signal handler, fsync or file I/O on stage changes.
use memmap2::MmapMut;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    OnceLock,
};

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq)]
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

static PAGE: OnceLock<MmapMut> = OnceLock::new();

fn word(page: &MmapMut) -> &AtomicU64 {
    // SAFETY: mmap is page aligned, 8 bytes long and exclusively accessed atomically
    // for the lifetime of this process. The file is private and never truncated live.
    unsafe { &*page.as_ptr().cast::<AtomicU64>() }
}

fn reset(slot: &AtomicU64) -> u64 {
    slot.fetch_and(!255, Ordering::Relaxed)
}

#[cfg(unix)]
pub fn install(file: &std::fs::File) -> Option<u64> {
    file.set_len(8).ok()?;
    // SAFETY: private noBackupFilesDir file, one process, installed once before engine init.
    let page = unsafe { MmapMut::map_mut(file).ok()? };
    PAGE.set(page).ok()?;
    Some(reset(word(PAGE.get()?)))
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
static ACTIVE: std::sync::Mutex<Active> = std::sync::Mutex::new(Active {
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
        let file = std::fs::File::create_new(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        file.set_len(8).unwrap();
        {
            let page = unsafe { MmapMut::map_mut(&file).unwrap() };
            Active::default().update(word(&page), 0, Phase::OpenRes as u8);
        }
        let next = unsafe { MmapMut::map_mut(&file).unwrap() };
        assert_eq!(next.len(), 8);
        assert_eq!(reset(word(&next)), 256 + Phase::OpenRes as u64);
        assert_eq!(reset(word(&next)), 256);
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
    fn phase_discriminants_match_kotlin_contract() {
        assert_eq!(Phase::Idle as u8, 0);
        assert_eq!(Phase::OpenEnc as u8, 6);
        assert_eq!(Phase::RunVae as u8, 11);
        assert_eq!(Phase::OpenMingDit as u8, 12);
        assert_eq!(Phase::OpenMingWave as u8, 13);
        assert_eq!(Phase::OpenMingPrefill as u8, 14);
        assert_eq!(Phase::OpenMingDecode as u8, 15);
    }
}
