//! `QttsContainer`-backed asset loader for ACE Music Flash (`model_arch == "ace_music"`).

use std::sync::Arc;
use serde::Deserialize;
use voice_contract::{ModelSource, TtsError};
use voice_hal::{quant::f16_to_f32, QuantDType};
use voice_nn::EmbeddingTable;
use voice_runtime::package::QttsContainer;
use voice_tokenizer::ByteLevelBpeTokenizer;

use crate::{config::{DIT_HIDDEN_DIM, LATENT_DIM, LM_MUSIC_FIRST, LM_VOCAB, LM_WIDTH, MUSIC_EMB_DIM, TEXT_DIM, TEXT_VOCAB_ROWS}, invalid};

pub const ACE_ARCH: &str = "ace_music";
pub const VK_DECODER_MAGIC: &[u8; 8] = b"ACEDEC01";
pub const VK_DECODER_ALIGN: usize = 256;
pub const MASK_EMB_ROWS: usize = 2;
pub const TIME_EMB_ROWS: usize = 4096;
pub const SILENCE_LATENT_ROWS: usize = 10_000;

/// Special token IDs parsed from `.qtts` `metadata.model_config`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub struct AceSpecialTokens {
    pub eos: u32, pub im_start: u32, pub im_end: u32, pub think_start: u32,
    pub think_end: u32, pub music_first: u32, pub music_count: u32,
}

impl AceSpecialTokens {
    pub fn validate(&self) -> Result<(), TtsError> {
        if self.music_first as usize != LM_MUSIC_FIRST || self.music_count as usize != LM_VOCAB {
            return Err(invalid(format!("music range [{}, +{}) != [{LM_MUSIC_FIRST}, +{LM_VOCAB})", self.music_first, self.music_count)));
        }
        for (name, id) in [("eos", self.eos), ("im_start", self.im_start), ("im_end", self.im_end), ("think_start", self.think_start), ("think_end", self.think_end)] {
            if id >= self.music_first { return Err(invalid(format!("special token {name}={id} overlaps music range"))); }
        }
        Ok(())
    }
}

/// Subset of `metadata.model_config` stored in PR #116 ACE `.qtts` containers.
#[derive(Debug, Clone, Deserialize)]
pub struct AceQttsConfig {
    #[serde(flatten)] pub special_tokens: AceSpecialTokens,
    pub capacity: usize, pub frames: usize, pub prompt_max: usize, pub lyrics_max: usize, pub text_budget: usize,
}

#[derive(Debug, Clone, Copy)]
struct ExpectedShapes { text_rows: usize, lm_text_rows: usize, music_rows: usize, time_rows: usize, silence_rows: usize, capacity: usize }

/// Zero-copy ACE Flash CPU/Vulkan asset bundle backed by a memory-mapped `QttsContainer`.
pub struct AceAssets {
    container: Arc<QttsContainer>,
    tokenizer: ByteLevelBpeTokenizer,
    qtts_cfg: AceQttsConfig,
    lm_norm_w: Vec<f32>,
    loop_decay: Vec<f32>,
    dit_null_token: Vec<f32>,
}

fn require_shape(c: &QttsContainer, name: &str, expected: &[u64]) -> Result<(), TtsError> {
    let (e, _) = c.tensor_bytes(name).ok_or_else(|| invalid(format!("missing tensor: {name}")))?;
    if e.ndim as usize != expected.len() || &e.shape[..expected.len()] != expected {
        return Err(invalid(format!("tensor {name} shape {:?} != expected {expected:?}", &e.shape[..e.ndim as usize])));
    }
    Ok(())
}

fn require_f32_vec(c: &QttsContainer, name: &str, len: usize) -> Result<Vec<f32>, TtsError> {
    require_shape(c, name, &[len as u64])?;
    let (e, _) = c.tensor_bytes(name).ok_or_else(|| invalid(format!("missing tensor: {name}")))?;
    if e.dtype != QuantDType::F32 { return Err(invalid(format!("tensor {name} expected F32, got {:?}", e.dtype))); }
    c.tensor_f32_vec_checked(name, len)
}

fn verify_vk_blob(bytes: &[u8]) -> Result<(), TtsError> {
    if bytes.len() < 16 || !bytes.len().is_multiple_of(VK_DECODER_ALIGN) || &bytes[..8] != VK_DECODER_MAGIC {
        return Err(invalid(format!("invalid ace.decoder.vk_blob (len={}, magic={:?})", bytes.len(), bytes.get(..8))));
    }
    Ok(())
}

fn lookup_row(table: &EmbeddingTable<'_>, row: usize, dst: &mut [f32]) -> Result<(), TtsError> { table.lookup(row, dst) }

impl AceAssets {
    pub fn open(source: &ModelSource) -> Result<Self, TtsError> { Self::from_container(Arc::new(QttsContainer::open(source)?)) }

    /// Wrap an already opened `QttsContainer` with strict PR #116 schema validation.
    pub fn from_container(container: Arc<QttsContainer>) -> Result<Self, TtsError> {
        if container.metadata.model_arch != ACE_ARCH {
            return Err(invalid(format!("expected model_arch {ACE_ARCH:?}, got {:?}", container.metadata.model_arch)));
        }
        let cfg: AceQttsConfig = serde_json::from_value(container.metadata.model_config.clone())
            .map_err(|e| invalid(format!("invalid ACE model_config: {e}")))?;
        let s = ExpectedShapes {
            text_rows: TEXT_VOCAB_ROWS, lm_text_rows: LM_MUSIC_FIRST, music_rows: LM_VOCAB,
            time_rows: TIME_EMB_ROWS, silence_rows: SILENCE_LATENT_ROWS, capacity: cfg.capacity,
        };
        Self::from_container_with_shapes(container, s, true)
    }

    fn from_container_with_shapes(container: Arc<QttsContainer>, s: ExpectedShapes, strict_specials: bool) -> Result<Self, TtsError> {
        if container.metadata.model_arch != ACE_ARCH {
            return Err(invalid(format!("expected model_arch {ACE_ARCH:?}, got {:?}", container.metadata.model_arch)));
        }
        let qtts_cfg: AceQttsConfig = serde_json::from_value(container.metadata.model_config.clone())
            .map_err(|e| invalid(format!("invalid ACE model_config: {e}")))?;
        if strict_specials { qtts_cfg.special_tokens.validate()?; }
        if qtts_cfg.frames == 0 || qtts_cfg.prompt_max == 0 || qtts_cfg.lyrics_max == 0 || qtts_cfg.text_budget == 0 || qtts_cfg.capacity <= qtts_cfg.frames {
            return Err(invalid("invalid ACE model_config dimensions"));
        }
        let tok_bytes = container.tokenizer_json_bytes().ok_or_else(|| invalid("ACE .qtts missing embedded tokenizer.json"))?;
        let tokenizer = ByteLevelBpeTokenizer::from_tokenizer_json_bytes(tok_bytes)?;
        tokenizer.validate_vocab_bounds(s.lm_text_rows)?;

        for (name, dims) in [
            ("ace.prompt.embed_tokens", [s.text_rows as u64, TEXT_DIM as u64]),
            ("ace.lyrics.embed_tokens", [s.text_rows as u64, TEXT_DIM as u64]),
            ("ace.lm.text_embed_tokens", [s.lm_text_rows as u64, LM_WIDTH as u64]),
            ("ace.lm.music_embed_tokens", [s.music_rows as u64, LM_WIDTH as u64]),
            ("ace.lm.loop_initial", [s.capacity as u64, LM_WIDTH as u64]),
            ("ace.dit.music_token_embed", [s.music_rows as u64, MUSIC_EMB_DIM as u64]),
            ("ace.dit.mask_embed", [MASK_EMB_ROWS as u64, DIT_HIDDEN_DIM as u64]),
            ("ace.dit.time_embed", [s.time_rows as u64, DIT_HIDDEN_DIM as u64]),
            ("ace.dit.silence_latents", [s.silence_rows as u64, LATENT_DIM as u64]),
        ] {
            require_shape(&container, name, &dims)?;
        }
        for name in ["ace.prompt.embed_tokens", "ace.lyrics.embed_tokens", "ace.lm.text_embed_tokens", "ace.lm.music_embed_tokens", "ace.lm.loop_initial", "ace.dit.music_token_embed", "ace.dit.time_embed"] {
            let _ = container.load_embedding(name)?;
        }
        let lm_norm_w = require_f32_vec(&container, "ace.lm.norm.weight", LM_WIDTH)?;
        let loop_decay = require_f32_vec(&container, "ace.lm.loop_decay", LM_WIDTH)?;
        let dit_null_token = require_f32_vec(&container, "ace.dit.null_token", DIT_HIDDEN_DIM)?;
        let (_, vk_bytes) = container.tensor_bytes("ace.decoder.vk_blob").ok_or_else(|| invalid("missing tensor: ace.decoder.vk_blob"))?;
        verify_vk_blob(vk_bytes)?;
        Ok(Self { container, tokenizer, qtts_cfg, lm_norm_w, loop_decay, dit_null_token })
    }

    pub fn config(&self) -> &AceQttsConfig { &self.qtts_cfg }
    pub fn special_tokens(&self) -> AceSpecialTokens { self.qtts_cfg.special_tokens }
    pub fn tokenizer(&self) -> &ByteLevelBpeTokenizer { &self.tokenizer }
    pub fn model_fp(&self) -> [u8; 16] { self.container.model_fingerprint }
    pub fn lm_norm_weight(&self) -> &[f32] { &self.lm_norm_w }
    pub fn loop_decay(&self) -> &[f32] { &self.loop_decay }
    pub fn dit_null_token(&self) -> &[f32] { &self.dit_null_token }

    pub fn vk_decoder_blob(&self) -> Result<&[u8], TtsError> {
        let (_, bytes) = self.container.tensor_bytes("ace.decoder.vk_blob").ok_or_else(|| invalid("missing ace.decoder.vk_blob"))?;
        verify_vk_blob(bytes)?;
        Ok(bytes)
    }

    fn embed_padded_text(&self, tensor: &str, ids: &[u32], padded_len: usize) -> Result<Vec<f32>, TtsError> {
        if ids.len() > padded_len { return Err(invalid(format!("{tensor} token count {} > padded_len {padded_len}", ids.len()))); }
        let table = self.container.load_embedding(tensor)?;
        let mut out = vec![0.0f32; padded_len.checked_mul(TEXT_DIM).ok_or_else(|| invalid("embed size overflow"))?];
        for (i, &id) in ids.iter().enumerate() { lookup_row(&table, id as usize, &mut out[i * TEXT_DIM..(i + 1) * TEXT_DIM])?; }
        Ok(out)
    }

    pub fn embed_prompt(&self, ids: &[u32], padded_len: usize) -> Result<Vec<f32>, TtsError> { self.embed_padded_text("ace.prompt.embed_tokens", ids, padded_len) }
    pub fn embed_lyrics(&self, ids: &[u32], padded_len: usize) -> Result<Vec<f32>, TtsError> { self.embed_padded_text("ace.lyrics.embed_tokens", ids, padded_len) }

    /// Embed mixed LM token IDs (`< music_first` -> text table, `[music_first, +music_count)` -> music table).
    pub fn embed_lm_ids(&self, ids: &[u32]) -> Result<Vec<f32>, TtsError> {
        let (text_tbl, music_tbl) = (self.container.load_embedding("ace.lm.text_embed_tokens")?, self.container.load_embedding("ace.lm.music_embed_tokens")?);
        let mf = self.qtts_cfg.special_tokens.music_first;
        let me = mf.checked_add(self.qtts_cfg.special_tokens.music_count).ok_or_else(|| invalid("music token range overflow"))?;
        let mut out = vec![0.0f32; ids.len().checked_mul(LM_WIDTH).ok_or_else(|| invalid("lm embed overflow"))?];
        for (i, &id) in ids.iter().enumerate() {
            let dst = &mut out[i * LM_WIDTH..(i + 1) * LM_WIDTH];
            if id < mf { lookup_row(&text_tbl, id as usize, dst)?; }
            else if id < me { lookup_row(&music_tbl, (id - mf) as usize, dst)?; }
            else { return Err(TtsError::InvalidArgument(format!("LM token id {id} out of range [0, {me})"))); }
        }
        Ok(out)
    }

    pub fn embed_lm_music(&self, music_id: usize, dst: &mut [f32]) -> Result<(), TtsError> { lookup_row(&self.container.load_embedding("ace.lm.music_embed_tokens")?, music_id, dst) }
    pub fn embed_dit_music(&self, music_id: usize, dst: &mut [f32]) -> Result<(), TtsError> { lookup_row(&self.container.load_embedding("ace.dit.music_token_embed")?, music_id, dst) }
    pub fn loop_initial_row(&self, pos: usize, dst: &mut [f32]) -> Result<(), TtsError> { lookup_row(&self.container.load_embedding("ace.lm.loop_initial")?, pos, dst) }

    pub fn eos_embeddings(&self) -> Result<(Vec<f32>, Vec<f32>), TtsError> {
        let tbl = self.container.load_embedding("ace.lm.text_embed_tokens")?;
        let (mut eos, mut im_end) = (vec![0.0f32; LM_WIDTH], vec![0.0f32; LM_WIDTH]);
        lookup_row(&tbl, self.qtts_cfg.special_tokens.eos as usize, &mut eos)?;
        lookup_row(&tbl, self.qtts_cfg.special_tokens.im_end as usize, &mut im_end)?;
        Ok((eos, im_end))
    }

    fn read_typed_row(&self, tensor: &str, row: usize, width: usize, eb: usize) -> Result<&[u8], TtsError> {
        let (_, bytes) = self.container.tensor_bytes(tensor).ok_or_else(|| invalid(format!("missing {tensor}")))?;
        let rb = width.checked_mul(eb).ok_or_else(|| invalid("row byte overflow"))?;
        let s = row.checked_mul(rb).ok_or_else(|| invalid("row offset overflow"))?;
        let e = s.checked_add(rb).ok_or_else(|| invalid("row end overflow"))?;
        bytes.get(s..e).ok_or_else(|| TtsError::InvalidArgument(format!("{tensor} row {row} out of bounds")))
    }

    pub fn dit_mask_embed(&self, mask_val: usize, dst: &mut [f32]) -> Result<(), TtsError> {
        if dst.len() != DIT_HIDDEN_DIM { return Err(TtsError::InvalidArgument("mask row len mismatch".into())); }
        for (d, &c) in dst.iter_mut().zip(self.read_typed_row("ace.dit.mask_embed", mask_val, DIT_HIDDEN_DIM, 4)?.as_chunks::<4>().0) { *d = f32::from_le_bytes(c); }
        Ok(())
    }

    pub fn dit_time_embed(&self, tick: usize, dst: &mut [f32]) -> Result<(), TtsError> {
        if dst.len() != DIT_HIDDEN_DIM { return Err(TtsError::InvalidArgument("time row len mismatch".into())); }
        for (d, &c) in dst.iter_mut().zip(self.read_typed_row("ace.dit.time_embed", tick, DIT_HIDDEN_DIM, 2)?.as_chunks::<2>().0) { *d = f16_to_f32(u16::from_le_bytes(c)); }
        Ok(())
    }

    pub fn silence_latent_row(&self, frame: usize, dst: &mut [f32]) -> Result<(), TtsError> {
        if dst.len() != LATENT_DIM { return Err(TtsError::InvalidArgument("silence row len mismatch".into())); }
        let (_, bytes) = self.container.tensor_bytes("ace.dit.silence_latents").ok_or_else(|| invalid("missing ace.dit.silence_latents"))?;
        let rows = bytes.len() / (LATENT_DIM * 4);
        if rows == 0 { return Err(invalid("empty ace.dit.silence_latents")); }
        for (d, &c) in dst.iter_mut().zip(self.read_typed_row("ace.dit.silence_latents", frame % rows, LATENT_DIM, 4)?.as_chunks::<4>().0) { *d = f32::from_le_bytes(c); }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::io::Write;
    use voice_hal::quant::{f16_from_f32, CanonicalQ8G32};
    use voice_runtime::package::{crc32_ieee, QTTS_MAGIC, QTTS_VERSION};

    pub(crate) fn mini_tokenizer_json() -> Vec<u8> {
        let mut vocab = serde_json::Map::new();
        let mut extra = 256u32;
        for b in 0u8..=255 {
            let ch = if matches!(b, 33..=126 | 161..=172 | 174..=255) { char::from_u32(b as u32).unwrap() } else { let c = char::from_u32(extra).unwrap(); extra += 1; c };
            vocab.insert(ch.to_string(), serde_json::json!(b));
        }
        serde_json::json!({"model": {"vocab": vocab, "merges": []}}).to_string().into_bytes()
    }

    fn q8_b(d: &[f32], r: usize, k: usize) -> Vec<u8> { CanonicalQ8G32::quantize_from_f32(d, r, k, 32).to_payload_bytes() }
    fn f16_b(d: &[f32]) -> Vec<u8> { d.iter().flat_map(|&v| f16_from_f32(v).to_le_bytes()).collect() }
    fn f32_b(d: &[f32]) -> Vec<u8> { d.iter().flat_map(|&v| v.to_le_bytes()).collect() }
    type ST<'a> = (&'a str, u16, u16, Vec<u64>, Vec<u8>);

    fn write_synth(path: &std::path::Path, arch: &str, bad_vk: bool) -> (ExpectedShapes, Vec<u8>) {
        let s = ExpectedShapes { text_rows: 260, lm_text_rows: 256, music_rows: 4, time_rows: 16, silence_rows: 8, capacity: 8 };
        let meta = serde_json::json!({"model_arch":arch,"model_id":"t","preset":"v1","sample_rate":48000,"frame_rate_hz":25.0,"model_config":{"eos":240,"im_start":241,"im_end":242,"think_start":243,"think_end":244,"music_first":256,"music_count":4,"capacity":8,"frames":4,"prompt_max":16,"lyrics_max":16,"text_budget":24}}).to_string().into_bytes();
        let tok = mini_tokenizer_json();
        let mut vocab = [256u32, 256, tok.len() as u32, 0].into_iter().chain(0..256).flat_map(u32::to_le_bytes).collect::<Vec<_>>();
        vocab.extend_from_slice(&tok);
        let (mut p_emb, mut lm_txt, mut lm_mus) = (vec![0.0; s.text_rows * TEXT_DIM], vec![0.0; s.lm_text_rows * LM_WIDTH], vec![0.0; s.music_rows * LM_WIDTH]);
        (p_emb[65 * TEXT_DIM], lm_txt[240 * LM_WIDTH], lm_txt[242 * LM_WIDTH], lm_mus[2 * LM_WIDTH]) = (1.5, 2.0, -3.0, 4.25);
        let mut vk = vec![0u8; 256];
        vk[..8].copy_from_slice(if bad_vk { b"BADMAGIC" } else { VK_DECODER_MAGIC });
        let tensors: Vec<ST<'_>> = vec![
            ("ace.prompt.embed_tokens", 3, 32, vec![s.text_rows as u64, TEXT_DIM as u64], q8_b(&p_emb, s.text_rows, TEXT_DIM)),
            ("ace.lyrics.embed_tokens", 3, 32, vec![s.text_rows as u64, TEXT_DIM as u64], q8_b(&vec![0.5; s.text_rows * TEXT_DIM], s.text_rows, TEXT_DIM)),
            ("ace.lm.text_embed_tokens", 3, 32, vec![s.lm_text_rows as u64, LM_WIDTH as u64], q8_b(&lm_txt, s.lm_text_rows, LM_WIDTH)),
            ("ace.lm.music_embed_tokens", 1, 0, vec![s.music_rows as u64, LM_WIDTH as u64], f16_b(&lm_mus)),
            ("ace.lm.norm.weight", 0, 0, vec![LM_WIDTH as u64], f32_b(&vec![0.0; LM_WIDTH])),
            ("ace.lm.loop_initial", 1, 0, vec![s.capacity as u64, LM_WIDTH as u64], f16_b(&vec![1.0; s.capacity * LM_WIDTH])),
            ("ace.lm.loop_decay", 0, 0, vec![LM_WIDTH as u64], f32_b(&vec![0.9; LM_WIDTH])),
            ("ace.dit.music_token_embed", 1, 0, vec![s.music_rows as u64, MUSIC_EMB_DIM as u64], f16_b(&vec![0.25; s.music_rows * MUSIC_EMB_DIM])),
            ("ace.dit.mask_embed", 0, 0, vec![2, DIT_HIDDEN_DIM as u64], f32_b(&vec![0.0; 2 * DIT_HIDDEN_DIM])),
            ("ace.dit.time_embed", 1, 0, vec![s.time_rows as u64, DIT_HIDDEN_DIM as u64], f16_b(&vec![0.5; s.time_rows * DIT_HIDDEN_DIM])),
            ("ace.dit.null_token", 0, 0, vec![DIT_HIDDEN_DIM as u64], f32_b(&vec![0.1; DIT_HIDDEN_DIM])),
            ("ace.dit.silence_latents", 0, 0, vec![s.silence_rows as u64, LATENT_DIM as u64], f32_b(&vec![0.2; s.silence_rows * LATENT_DIM])),
            ("ace.decoder.vk_blob", 1, 0, vec![(vk.len() / 2) as u64], vk.clone()),
        ];
        let a64 = |v: u64| v.div_ceil(64) * 64;
        let (meta_off, vocab_off) = (128u64, a64(128 + meta.len() as u64));
        let idx_off = a64(vocab_off + vocab.len() as u64);
        let (mut idx, mut rel, mut d_off) = (Vec::new(), Vec::new(), a64(idx_off + tensors.iter().map(|(n, ..)| 64 + n.len() as u64).sum::<u64>()));
        for (n, dt, gs, sh, p) in &tensors {
            idx.extend_from_slice(&(n.len() as u32).to_le_bytes()); idx.extend_from_slice(n.as_bytes());
            for v in [0u16, *dt, *gs, sh.len() as u16] { idx.extend_from_slice(&v.to_le_bytes()); }
            for i in 0..4 { idx.extend_from_slice(&sh.get(i).copied().unwrap_or(0).to_le_bytes()); }
            idx.extend_from_slice(&d_off.to_le_bytes()); idx.extend_from_slice(&(p.len() as u64).to_le_bytes());
            rel.push((d_off as usize, p.as_slice())); d_off = a64(d_off + p.len() as u64);
        }
        let mut buf = vec![0u8; d_off as usize];
        buf[..8].copy_from_slice(QTTS_MAGIC); buf[8..12].copy_from_slice(&QTTS_VERSION.to_le_bytes()); buf[16..32].copy_from_slice(&[0xAB; 16]);
        for (o, v) in [(32, meta_off), (40, meta.len() as u64), (48, vocab_off), (56, vocab.len() as u64), (80, idx_off), (88, idx.len() as u64)] { buf[o..o + 8].copy_from_slice(&v.to_le_bytes()); }
        buf[96..100].copy_from_slice(&(tensors.len() as u32).to_le_bytes());
        buf[meta_off as usize..meta_off as usize + meta.len()].copy_from_slice(&meta);
        buf[vocab_off as usize..vocab_off as usize + vocab.len()].copy_from_slice(&vocab);
        buf[idx_off as usize..idx_off as usize + idx.len()].copy_from_slice(&idx);
        for (o, p) in rel { buf[o..o + p.len()].copy_from_slice(p); }
        let crc = crc32_ieee(&buf[..100]); buf[100..104].copy_from_slice(&crc.to_le_bytes());
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::File::create(path).unwrap().write_all(&buf).unwrap();
        (s, vk)
    }

    #[test]
    fn loads_synthetic_qtts_and_rejects_bad_arch_or_vk_magic() {
        let dir = std::path::Path::new("/mnt/data2/kenji/tmp/ace-rust-frontend/assets_test");
        let open = |p: &std::path::Path| Arc::new(QttsContainer::open(&ModelSource::FilePath(p.to_string_lossy().into())).unwrap());
        let (ok_p, bad_a, bad_v) = (dir.join("ok.qtts"), dir.join("bad_arch.qtts"), dir.join("bad_vk.qtts"));
        let (s, vk) = write_synth(&ok_p, ACE_ARCH, false);
        let a = AceAssets::from_container_with_shapes(open(&ok_p), s, false).unwrap();
        assert_eq!((a.model_fp(), a.vk_decoder_blob().unwrap()), ([0xAB; 16], vk.as_slice()));
        let pe = a.embed_prompt(&[65], 3).unwrap();
        assert!((pe[0] - 1.5).abs() < 0.05 && pe[TEXT_DIM..].iter().all(|&v| v == 0.0) && a.embed_prompt(&[1, 2], 1).is_err());
        let lm = a.embed_lm_ids(&[240, 258]).unwrap();
        assert!((lm[0] - 2.0).abs() < 0.05 && (lm[LM_WIDTH] - 4.25).abs() < 1e-3 && a.embed_lm_ids(&[260]).is_err());
        let (eos, im_end) = a.eos_embeddings().unwrap();
        assert!((eos[0] - 2.0).abs() < 0.05 && (im_end[0] + 3.0).abs() < 0.05);
        let (s2, _) = write_synth(&bad_a, "voxcpm15", false);
        let (s3, _) = write_synth(&bad_v, ACE_ARCH, true);
        assert!(AceAssets::from_container_with_shapes(open(&bad_a), s2, false).is_err());
        assert!(AceAssets::from_container_with_shapes(open(&bad_v), s3, false).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }
}
