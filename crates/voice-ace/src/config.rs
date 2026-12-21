//! Manifest-driven configuration and pure layout helpers for ACE Music Flash.

use std::path::Path;

use serde::Deserialize;
use voice_contract::TtsError;

pub const LATENT_DIM: usize = 128;
pub const TEXT_DIM: usize = 1024;
pub const DIT_HIDDEN_DIM: usize = 2048;
pub const MUSIC_EMB_DIM: usize = 512;
pub const TIME_ROWS: usize = 2;
pub const LM_WIDTH: usize = 2048;
pub const LM_VOCAB: usize = 32768;
pub const MIN_CAPACITY: usize = 8;
pub const MAX_CAPACITY: usize = 24576;
pub const RECURRENT_MAX_SLOTS: u8 = 4;
pub const RECURRENT_SLOT_SHIFT: u32 = 24;
pub const RECURRENT_SEQ_POS_MAX: usize = 0x00FF_FFFF;

const COND_FLOATS_PER_FRAME: usize =
    LATENT_DIM + LATENT_DIM + DIT_HIDDEN_DIM + DIT_HIDDEN_DIM + MUSIC_EMB_DIM;

fn invalid(msg: impl Into<String>) -> TtsError {
    TtsError::InvalidModel(msg.into())
}

/// Parse a Hexagon target bucket such as `"v75"` or `"v79"` into its numeric arch.
pub fn parse_target_arch(target: &str) -> Result<u16, TtsError> {
    let digits = target.strip_prefix('v').ok_or_else(|| invalid("target must start with 'v'"))?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(invalid(format!("target must be v<arch>: {target:?}")));
    }
    let arch: u16 = digits.parse().map_err(|_| invalid("target arch out of range"))?;
    if arch == 0 {
        return Err(invalid("target arch must be > 0"));
    }
    Ok(arch)
}

/// Compute the 128-aligned control row width matching `cache_graph.layout`.
pub fn ctrl_width(capacity: usize, max_n: usize) -> Result<usize, TtsError> {
    if !(MIN_CAPACITY..=MAX_CAPACITY).contains(&capacity) || max_n == 0 {
        return Err(invalid(format!("invalid ctrl_width args: capacity={capacity}, max_n={max_n}")));
    }
    let raw = 64usize
        .checked_add(capacity)
        .and_then(|v| v.checked_add(max_n))
        .and_then(|v| v.checked_add(127))
        .ok_or_else(|| invalid("ctrl_width overflow"))?;
    Ok((raw / 128) * 128)
}

/// Pack `(slot, pos)` into ABI v3 `seq_pos` (`plugins/voice-plugin-qnn/graph_plan.h`).
///
/// Bits `[31:24]` hold `slot` (`< RECURRENT_MAX_SLOTS`) and bits `[23:0]` hold `pos` (`<= 0x00FF_FFFF`).
pub fn pack_recurrent_seq_pos(slot: u8, pos: usize) -> Result<u32, TtsError> {
    if slot >= RECURRENT_MAX_SLOTS {
        return Err(invalid(format!("slot {slot} >= RECURRENT_MAX_SLOTS ({RECURRENT_MAX_SLOTS})")));
    }
    if pos > RECURRENT_SEQ_POS_MAX {
        return Err(invalid(format!("seq_pos {pos} exceeds {RECURRENT_SEQ_POS_MAX:#x}")));
    }
    Ok(((slot as u32) << RECURRENT_SLOT_SHIFT) | (pos as u32))
}

/// Exact FP32 element count of a packed DiT `condition` file (`tools/ace-flash/npu/condition.py`).
pub fn expected_condition_floats(prompt_len: usize, lyrics_len: usize, frames: usize) -> Result<usize, TtsError> {
    if prompt_len == 0 || lyrics_len == 0 || frames == 0 {
        return Err(invalid("prompt_len, lyrics_len, and frames must be > 0"));
    }
    let text = prompt_len
        .checked_add(lyrics_len)
        .and_then(|t| t.checked_mul(TEXT_DIM))
        .ok_or_else(|| invalid("condition text floats overflow"))?;
    frames
        .checked_mul(COND_FLOATS_PER_FRAME)
        .and_then(|v| v.checked_add(TIME_ROWS * LATENT_DIM))
        .and_then(|v| v.checked_add(text))
        .ok_or_else(|| invalid("condition float count overflow"))
}

/// Runtime configuration for an ACE Music Flash bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AceConfig {
    pub target: String,
    pub capacity: usize,
    pub frames: usize,
    pub prefill: usize,
    pub prompt_len: usize,
    pub lyrics_len: usize,
    pub dit_seq: usize,
    pub include_decoder: bool,
    pub loop_depth: usize,
    pub dit_steps: usize,
    pub dit_cache: u32,
    pub tokens: usize,
}

#[derive(Debug, Deserialize)]
struct ManifestDto {
    target: String,
    capacity: usize,
    frames: usize,
    prefill: usize,
    prompt_len: usize,
    lyrics_len: usize,
    dit_seq: usize,
    #[serde(default)]
    include_decoder: Option<bool>,
    #[serde(default)]
    decoder_backend: Option<String>,
    #[serde(default)]
    loop_depth: Option<usize>,
    #[serde(default)]
    dit_steps: Option<usize>,
    #[serde(default)]
    dit_cache: Option<u32>,
    #[serde(default)]
    tokens: Option<usize>,
}

impl AceConfig {
    pub fn from_manifest_json(json: &str) -> Result<Self, TtsError> {
        let dto: ManifestDto = serde_json::from_str(json).map_err(|e| invalid(format!("bad manifest JSON: {e}")))?;
        let include_decoder = match (dto.include_decoder, dto.decoder_backend.as_deref()) {
            (Some(v), _) => v,
            (None, Some("qnn")) => true,
            (None, Some("vulkan")) | (None, None) => false,
            (None, Some(other)) => return Err(invalid(format!("unsupported decoder_backend: {other:?}"))),
        };
        let cfg = Self {
            target: dto.target, capacity: dto.capacity, frames: dto.frames, prefill: dto.prefill,
            prompt_len: dto.prompt_len, lyrics_len: dto.lyrics_len, dit_seq: dto.dit_seq, include_decoder,
            loop_depth: dto.loop_depth.unwrap_or(2), dit_steps: dto.dit_steps.unwrap_or(15),
            dit_cache: dto.dit_cache.unwrap_or(0), tokens: dto.tokens.unwrap_or(dto.frames),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn from_manifest_path(path: &Path) -> Result<Self, TtsError> {
        let text = std::fs::read_to_string(path).map_err(|e| invalid(format!("read {}: {e}", path.display())))?;
        Self::from_manifest_json(&text)
    }

    pub fn validate(&self) -> Result<(), TtsError> {
        parse_target_arch(&self.target)?;
        if !(MIN_CAPACITY..=MAX_CAPACITY).contains(&self.capacity) {
            return Err(invalid(format!("capacity {} out of range", self.capacity)));
        }
        if self.frames == 0 || self.prompt_len == 0 || self.lyrics_len == 0 {
            return Err(invalid("frames, prompt_len, and lyrics_len must be > 0"));
        }
        if (self.prefill != 8 && self.prefill != 16) || self.prefill > self.capacity {
            return Err(invalid(format!("invalid prefill {}", self.prefill)));
        }
        let expected_seq = 2usize
            .checked_add(self.prompt_len)
            .and_then(|v| v.checked_add(self.lyrics_len))
            .and_then(|v| v.checked_add(self.frames))
            .ok_or_else(|| invalid("dit_seq overflow"))?;
        if self.dit_seq != expected_seq {
            return Err(invalid(format!("dit_seq {} != expected {expected_seq}", self.dit_seq)));
        }
        if (self.loop_depth != 1 && self.loop_depth != 2) || self.dit_steps == 0 || self.dit_cache > 2 || self.tokens == 0 || self.tokens > self.capacity {
            return Err(invalid("invalid runtime parameter in AceConfig"));
        }
        Ok(())
    }

    pub fn target_arch(&self) -> Result<u16, TtsError> { parse_target_arch(&self.target) }
    pub fn ctrl_width(&self) -> Result<usize, TtsError> { ctrl_width(self.capacity, self.prefill.max(16)) }
    pub fn condition_floats(&self) -> Result<usize, TtsError> { expected_condition_floats(self.prompt_len, self.lyrics_len, self.frames) }
    pub fn dit_prefix(&self) -> usize { 2 + self.prompt_len + self.lyrics_len }
    pub fn window_secs(&self) -> f64 { self.tokens as f64 / 25.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest_json(target: &str, cap: usize, frames: usize, prefill: usize, p: usize, l: usize, backend: &str) -> String {
        let dit_seq = 2 + p + l + frames;
        format!(
            r#"{{"target":"{target}","capacity":{cap},"frames":{frames},"prefill":{prefill},"prompt_len":{p},"lyrics_len":{l},"dit_seq":{dit_seq},"decoder_backend":"{backend}"}}"#
        )
    }

    #[test]
    fn parses_v79_short_and_v75_long_manifests() {
        let s = AceConfig::from_manifest_json(&manifest_json("v79", 328, 128, 16, 122, 27, "vulkan")).unwrap();
        assert_eq!((s.target_arch().unwrap(), s.ctrl_width().unwrap(), s.tokens), (79, 512, 128));
        assert!(!s.include_decoder);
        assert_eq!(s.condition_floats().unwrap(), 6058 * 128);

        let l = AceConfig::from_manifest_json(&manifest_json("v75", 1104, 768, 8, 147, 91, "qnn")).unwrap();
        assert_eq!((l.target_arch().unwrap(), l.ctrl_width().unwrap(), l.dit_prefix()), (75, 1280, 240));
        assert!(l.include_decoder);
        assert_eq!(l.condition_floats().unwrap(), 768 * 4864 + 256 + 238 * 1024);
    }

    #[test]
    fn rejects_invalid_manifest_configs() {
        for json in [
            manifest_json("v0", 328, 128, 16, 122, 27, "vulkan"),
            manifest_json("sm8750", 328, 128, 16, 122, 27, "vulkan"),
            manifest_json("v79", 24577, 128, 16, 122, 27, "vulkan"),
            manifest_json("v79", 7, 4, 8, 1, 1, "vulkan"),
            manifest_json("v79", 12, 4, 16, 1, 1, "vulkan"),
            manifest_json("v79", 328, 0, 16, 122, 27, "vulkan"),
            manifest_json("v79", 328, 128, 16, 0, 27, "vulkan"),
            manifest_json("v79", 328, 128, 16, 122, 27, "metal"),
            r#"{"target":"v79","capacity":328,"frames":128,"prefill":16,"prompt_len":122,"lyrics_len":27,"dit_seq":280}"#.into(),
        ] {
            assert!(AceConfig::from_manifest_json(&json).is_err(), "expected err: {json}");
        }
        let mut c = AceConfig::from_manifest_json(&manifest_json("v79", 328, 128, 16, 122, 27, "vulkan")).unwrap();
        for f in [
            (|x: &mut AceConfig| x.loop_depth = 3) as fn(&mut AceConfig),
            |x| x.dit_steps = 0,
            |x| x.dit_cache = 3,
            |x| x.tokens = 329,
        ] {
            let mut bad = c.clone();
            f(&mut bad);
            assert!(bad.validate().is_err());
        }
        c.include_decoder = true;
        assert!(c.validate().is_ok());
    }

    #[test]
    fn pack_recurrent_seq_pos_boundaries() {
        assert_eq!(pack_recurrent_seq_pos(0, 0).unwrap(), 0);
        assert_eq!(pack_recurrent_seq_pos(0, 0x00FF_FFFF).unwrap(), 0x00FF_FFFF);
        assert_eq!(pack_recurrent_seq_pos(3, 0).unwrap(), 0x0300_0000);
        assert_eq!(pack_recurrent_seq_pos(3, 0x00FF_FFFF).unwrap(), 0x03FF_FFFF);
        assert!(pack_recurrent_seq_pos(4, 0).is_err());
        assert!(pack_recurrent_seq_pos(255, 0).is_err());
        assert!(pack_recurrent_seq_pos(0, 0x0100_0000).is_err());
        assert!(pack_recurrent_seq_pos(3, 0x0100_0000).is_err());
    }

    #[test]
    fn ctrl_width_and_condition_floats_match_python() {
        assert_eq!((ctrl_width(328, 16).unwrap(), ctrl_width(1104, 16).unwrap(), ctrl_width(8, 8).unwrap()), (512, 1280, 128));
        assert!(ctrl_width(7, 8).is_err() && ctrl_width(24577, 16).is_err() && ctrl_width(328, 0).is_err());
        assert_eq!(expected_condition_floats(122, 27, 128).unwrap(), 6058 * 128);
        assert_eq!(expected_condition_floats(147, 91, 768).unwrap(), 768 * 4864 + 256 + 238 * 1024);
        assert!(expected_condition_floats(0, 27, 128).is_err() && expected_condition_floats(usize::MAX, 1, 1).is_err());
    }
}
