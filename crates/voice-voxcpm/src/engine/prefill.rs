//! VoxCPM sentence prefill (both standard and VoxCPM2 reference-isolated KV prefix reuse)
//! and prompt token budgeting helpers.

use voice_contract::TtsError;
use voice_hal::{ClusterThreadPool, StaticArena};
use voice_nn::KvCache;
use voice_runtime::diagnostics;
use voice_runtime::observation;

use crate::accel::LmBackboneSession;
use crate::backbone::MiniCpmScratch;
use crate::shared_cache::hash_ref_audio_prefix;
use crate::tokenizer::VoxCpmTokenizer;
use crate::{
    VoxCpmVoicePrompt, VOXCPM2_REF_AUDIO_END_TOKEN, VOXCPM2_REF_AUDIO_START_TOKEN,
    VOXCPM2_REF_PREFIX_MAX_PATCHES,
};
use voice_contract::CancelToken;

use super::{EncodePatchesCtx, PrefilledSentence, VoxCpm15Engine, VoxCpmGenerateConfig};

pub(super) struct PrefillCtx<'a, 'b> {
    pub(super) pool: &'a ClusterThreadPool,
    pub(super) arena: &'a StaticArena,
    pub(super) ext_lm: Option<&'a mut (dyn LmBackboneSession + 'b)>,
    pub(super) enc_seq: &'a mut [f32],
    pub(super) fsq_latent: &'a mut [f32],
    pub(super) scratch: &'a mut MiniCpmScratch,
}

impl<'a> VoxCpm15Engine<'a> {
    /// Compute the exact prefill token length for a VoxCPM2 controlled utterance using the exact
    /// same `resolve_ref_controlled_prompt_tokens` budgeting path as prefill.
    pub fn exact_controlled_prefill_len(
        &self,
        ref_patches: usize,
        sentence: &str,
        control: &str,
    ) -> usize {
        let ref_len = ref_patches.min(VOXCPM2_REF_PREFIX_MAX_PATCHES);
        let (control_tokens, target_tokens, _) = resolve_ref_controlled_prompt_tokens(
            &self.tokenizer,
            ref_len,
            sentence,
            Some(control),
            self.rope.max_seq,
            self.external_lm_max_seq(),
        );
        ref_len + 2 + control_tokens.len() + target_tokens.len()
    }

    /// VoxCPM2 native reference-only prefill with in-place persistent HTP LM KV prefix reuse:
    /// `[103 (<|ref_audio_start|>), ref_audio_patches[0..ref_len], 104 (<|ref_audio_end|>), target_text..., 101 (<|audio_start|>)]`.
    fn prefill_sentence_ref_isolated(
        &self,
        ctx: &mut PrefillCtx<'_, '_>,
        sentence: &str,
        pr: &VoxCpmVoicePrompt,
        cfg: &VoxCpmGenerateConfig,
        cancel: &CancelToken,
    ) -> Result<Option<PrefilledSentence>, TtsError> {
        let pool = ctx.pool;
        let arena = ctx.arena;
        let mut ext_lm = ctx.ext_lm.as_deref_mut();
        let h = self.dims.hidden_size;
        let pd = self.dims.patch_size * self.dims.feat_dim;
        let kv_dim = self.dims.num_kv_heads * self.dims.head_dim;

        let ref_len = pr.prompt_patches.len().min(VOXCPM2_REF_PREFIX_MAX_PATCHES);
        let ext_lm_max_seq = ext_lm.as_deref().map(|lm| lm.max_seq());
        let (control_tokens, target_tokens, target_text_len) = resolve_ref_controlled_prompt_tokens(
            &self.tokenizer,
            ref_len,
            sentence,
            cfg.style_control.as_deref(),
            self.rope.max_seq,
            ext_lm_max_seq,
        );
        if is_empty_prompt_tokens(&target_tokens, target_text_len) {
            return Ok(None);
        }
        let prefix_len = ref_len + 2 + control_tokens.len(); // 103 + ref_len + 104 + control_tokens
        let prefill_len = prefix_len + target_tokens.len();

        let effective_max_len = compute_prefill_effective_max_len(
            prefill_len,
            target_text_len,
            cfg,
            self.rope.max_seq,
            ext_lm_max_seq,
        )?;
        let total_max_seq = (prefill_len + effective_max_len + 2).min(self.rope.max_seq);
        let (mut base_kv, mut res_kv) = if ext_lm.is_some() {
            (KvCache::new(0, kv_dim, 1), KvCache::new(0, kv_dim, 1))
        } else {
            (
                KvCache::new(self.dims.base_lm_layers, kv_dim, total_max_seq),
                KvCache::new(self.dims.residual_lm_layers, kv_dim, total_max_seq),
            )
        };
        let cpu = self.cpu_backend(pool, arena);

        let scale_emb = if self.dims.use_mup {
            self.dims.scale_emb
        } else {
            1.0f32
        };
        let prefix_cond = vec![0.0f32; pd];
        let prefix_hash = hash_ref_audio_prefix(&pr.prompt_patches[..ref_len], &control_tokens);
        let prefill_hint = cfg.prefill_perf_hint.unwrap_or(cfg.perf_hint);
        let prefix_hit = !observation::checking() && ext_lm
            .as_deref()
            .is_some_and(|lm| lm.has_cached_prefix(prefix_hash, prefix_len));

        if prefix_hit {
            // FAST PATH: KV[0..prefix_len] is already populated in HTP for both base_lm & res_lm.
            // Only prefill the target text tokens `[prefix_len..prefill_len)` (all text_mask=1, feat_mask=0).
            let ext_lm = ext_lm.expect("prefix_hit implies ext_lm");
            let seq_len = target_tokens.len();
            let mut hidden = vec![0.0f32; seq_len * h];
            for (idx, &tok) in target_tokens.iter().enumerate() {
                self.embed_tokens.lookup_clamped_scaled(
                    tok as usize,
                    scale_emb,
                    &mut hidden[idx * h..(idx + 1) * h],
                );
            }
            let hd = self.dims.head_dim;
            let mut rope_cos_buf = vec![0.0f32; seq_len * hd];
            let mut rope_sin_buf = vec![0.0f32; seq_len * hd];
            for i in 0..seq_len {
                let pos_idx = prefix_len + i;
                self.rope.fill_cos_sin_full(
                    pos_idx,
                    &mut rope_cos_buf[i * hd..(i + 1) * hd],
                    &mut rope_sin_buf[i * hd..(i + 1) * hd],
                );
            }
            let mut prefill_out = vec![0.0f32; seq_len * h];
            ext_lm.prefill_base(
                &hidden,
                prefix_len,
                seq_len,
                &rope_cos_buf,
                &rope_sin_buf,
                prefill_hint,
                &mut prefill_out,
                cancel,
            )?;
            // Target tokens all have feat_mask == 0 => skip FSQ & zero feat_embed half.
            let lm_hidden = prefill_out[(seq_len - 1) * h..seq_len * h].to_vec();
            let mut res_in = vec![0.0f32; seq_len * h];
            if let Some(fusion_proj) = self.fusion_concat_proj.as_ref() {
                let mut cat_buf = vec![0.0f32; seq_len * 2 * h];
                for i in 0..seq_len {
                    cat_buf[i * 2 * h..i * 2 * h + h]
                        .copy_from_slice(&prefill_out[i * h..(i + 1) * h]);
                }
                fusion_proj.forward(&cpu, seq_len, &cat_buf, &mut res_in);
            } else {
                res_in.copy_from_slice(&prefill_out);
            }
            let mut res_out = vec![0.0f32; seq_len * h];
            ext_lm.prefill_res(
                &res_in,
                prefix_len,
                seq_len,
                prefill_hint,
                &mut res_out,
                cancel,
            )?;
            let res_hidden = res_out[(seq_len - 1) * h..seq_len * h].to_vec();
            diagnostics::log(|| {
                format!(
                    "stage=vox_prefill mode=ref_iso_kv_hit prefix_len={prefix_len} target_len={seq_len}"
                )
            });
            return Ok(Some(PrefilledSentence {
                target_text_len,
                prefill_len,
                effective_max_len,
                base_kv,
                res_kv,
                lm_hidden,
                res_hidden,
                prefix_cond,
            }));
        }

        // COLD PATH: Build `[103, ref_patches[..ref_len], 104, target_tokens...]`
        let mut hidden = vec![0.0f32; prefill_len * h];
        self.embed_tokens.lookup_clamped_scaled(
            VOXCPM2_REF_AUDIO_START_TOKEN as usize,
            scale_emb,
            &mut hidden[0..h],
        );
        let mut prompt_feat_embeds = vec![0.0f32; ref_len * h];
        if let Some(cached) = pr.cached_feat_embeds.as_ref().filter(|c| {
            c.len() == pr.prompt_patches.len() * h || c.len() == ref_len * h
        }) {
            prompt_feat_embeds.copy_from_slice(&cached[..ref_len * h]);
            hidden[h..(1 + ref_len) * h].copy_from_slice(&prompt_feat_embeds);
        } else {
            for (a, patch) in pr.prompt_patches[..ref_len].iter().enumerate() {
                if patch.len() != pd {
                    return Err(TtsError::InvalidArgument(format!(
                        "VoxCPM prompt patch dim mismatch: got {}, expected {pd}",
                        patch.len()
                    )));
                }
                let feat_dst = &mut prompt_feat_embeds[a * h..(a + 1) * h];
                let mut enc_ctx = EncodePatchesCtx {
                    pool,
                    arena,
                    perf_hint: prefill_hint,
                    enc_seq: &mut *ctx.enc_seq,
                    enc_cls: &mut [],
                    scratch: &mut *ctx.scratch,
                };
                self.encode_single_patch(&mut enc_ctx, patch, feat_dst, cancel)?;
                let pos_idx = 1 + a;
                hidden[pos_idx * h..(pos_idx + 1) * h].copy_from_slice(feat_dst);
            }
        }
        self.embed_tokens.lookup_clamped_scaled(
            VOXCPM2_REF_AUDIO_END_TOKEN as usize,
            scale_emb,
            &mut hidden[(1 + ref_len) * h..(2 + ref_len) * h],
        );
        for (idx, &tok) in control_tokens.iter().enumerate() {
            let pos_idx = (2 + ref_len) + idx;
            self.embed_tokens.lookup_clamped_scaled(
                tok as usize,
                scale_emb,
                &mut hidden[pos_idx * h..(pos_idx + 1) * h],
            );
        }
        for (idx, &tok) in target_tokens.iter().enumerate() {
            let pos_idx = prefix_len + idx;
            self.embed_tokens.lookup_clamped_scaled(
                tok as usize,
                scale_emb,
                &mut hidden[pos_idx * h..(pos_idx + 1) * h],
            );
        }

        if let Some(ext_lm) = ext_lm.as_deref_mut() {
            let hd = self.dims.head_dim;
            let mut rope_cos_buf = vec![0.0f32; prefill_len * hd];
            let mut rope_sin_buf = vec![0.0f32; prefill_len * hd];
            for pos_idx in 0..prefill_len {
                self.rope.fill_cos_sin_full(
                    pos_idx,
                    &mut rope_cos_buf[pos_idx * hd..(pos_idx + 1) * hd],
                    &mut rope_sin_buf[pos_idx * hd..(pos_idx + 1) * hd],
                );
            }
            let mut prefill_out = vec![0.0f32; prefill_len * h];
            ext_lm.prefill_base(
                &hidden,
                0,
                prefill_len,
                &rope_cos_buf,
                &rope_sin_buf,
                prefill_hint,
                &mut prefill_out,
                cancel,
            )?;
            hidden.copy_from_slice(&prefill_out);
        } else {
            let base_lm = self.base_lm.as_ref().ok_or_else(|| {
                TtsError::InvalidArgument(
                    "VoxCPM CPU base_lm missing (disable FullHtpVox2 for batched mode)".into(),
                )
            })?;
            base_lm.forward_prefill_causal(
                &cpu,
                &self.rope,
                &mut hidden,
                &mut base_kv,
                ctx.scratch,
                cancel,
            )?;
        }

        // Apply FSQ ONLY on ref audio positions (`1..1+ref_len`).
        let mut fsq_out = vec![0.0f32; h];
        for a in 0..ref_len {
            let pos_idx = 1 + a;
            let row = &mut hidden[pos_idx * h..(pos_idx + 1) * h];
            self.fsq_layer
                .forward_one(&cpu, row, ctx.fsq_latent, &mut fsq_out);
            row.copy_from_slice(&fsq_out);
        }
        let lm_hidden = hidden[(prefill_len - 1) * h..prefill_len * h].to_vec();

        if let Some(fusion_proj) = self.fusion_concat_proj.as_ref() {
            let mut cat_buf = vec![0.0f32; prefill_len * 2 * h];
            for pos_idx in 0..prefill_len {
                let dst = &mut cat_buf[pos_idx * 2 * h..(pos_idx + 1) * 2 * h];
                dst[..h].copy_from_slice(&hidden[pos_idx * h..(pos_idx + 1) * h]);
                if (1..1 + ref_len).contains(&pos_idx) {
                    let a = pos_idx - 1;
                    dst[h..2 * h].copy_from_slice(&prompt_feat_embeds[a * h..(a + 1) * h]);
                }
            }
            fusion_proj.forward(&cpu, prefill_len, &cat_buf, &mut hidden);
        } else {
            for a in 0..ref_len {
                let pos_idx = 1 + a;
                let row = &mut hidden[pos_idx * h..(pos_idx + 1) * h];
                let feat = &prompt_feat_embeds[a * h..(a + 1) * h];
                for j in 0..h {
                    row[j] += feat[j];
                }
            }
        }
        if let Some(ext_lm) = ext_lm {
            let mut prefill_out = vec![0.0f32; prefill_len * h];
            ext_lm.prefill_res(
                &hidden,
                0,
                prefill_len,
                prefill_hint,
                &mut prefill_out,
                cancel,
            )?;
            hidden.copy_from_slice(&prefill_out);
            ext_lm.mark_prefix_cached(prefix_hash, prefix_len);
        } else {
            let residual_lm = self.residual_lm.as_ref().ok_or_else(|| {
                TtsError::InvalidArgument(
                    "VoxCPM CPU residual_lm missing (disable FullHtpVox2 for batched mode)".into(),
                )
            })?;
            residual_lm.forward_prefill_causal(
                &cpu,
                &self.rope,
                &mut hidden,
                &mut res_kv,
                ctx.scratch,
                cancel,
            )?;
        }
        let res_hidden = hidden[(prefill_len - 1) * h..prefill_len * h].to_vec();
        diagnostics::log(|| {
            format!(
                "stage=vox_prefill mode=ref_iso_kv_miss prefix_len={prefix_len} target_len={}",
                target_tokens.len()
            )
        });
        Ok(Some(PrefilledSentence {
            target_text_len,
            prefill_len,
            effective_max_len,
            base_kv,
            res_kv,
            lm_hidden,
            res_hidden,
            prefix_cond,
        }))
    }

    /// Prefill one sentence (text tokens + optional voice prompt patches) into fresh
    /// `(base_kv, res_kv)` caches, returning `Ok(None)` when the text encodes to 0 tokens.
    pub(super) fn prefill_sentence(
        &self,
        ctx: &mut PrefillCtx<'_, '_>,
        sentence: &str,
        active_prompt: Option<&VoxCpmVoicePrompt>,
        cfg: &VoxCpmGenerateConfig,
        cancel: &CancelToken,
    ) -> Result<Option<PrefilledSentence>, TtsError> {
        if let (true, true, Some(pr)) = (
            self.dims.is_v2,
            cfg.use_ref_audio_prefix_cache,
            active_prompt,
        ) {
            if !pr.prompt_patches.is_empty() {
                return self.prefill_sentence_ref_isolated(ctx, sentence, pr, cfg, cancel);
            }
        }
        let pool = ctx.pool;
        let arena = ctx.arena;
        let mut ext_lm = ctx.ext_lm.as_deref_mut();

        let h = self.dims.hidden_size;
        let pd = self.dims.patch_size * self.dims.feat_dim;
        let kv_dim = self.dims.num_kv_heads * self.dims.head_dim;
        let prefill_hint = cfg.prefill_perf_hint.unwrap_or(cfg.perf_hint);

        let (prompt_tokens, target_text_len) = if let Some(pr) = active_prompt {
            let mut combined = String::with_capacity(pr.prompt_text.len() + sentence.len());
            combined.push_str(&pr.prompt_text);
            combined.push_str(sentence);
            let (full_tokens, _) = self.tokenizer.encode_tts_prompt(&combined);
            let (_, tgt_len) = self.tokenizer.encode_tts_prompt(sentence);
            (full_tokens, tgt_len)
        } else {
            encode_cold_start_prompt_tokens(
                &self.tokenizer,
                self.dims.is_v2,
                sentence,
                cfg.style_control.as_deref(),
            )
        };
        let text_prefill_len = prompt_tokens.len();
        let audio_prompt_len = active_prompt.map_or(0, |pr| pr.prompt_patches.len());
        let prefill_len = text_prefill_len + audio_prompt_len;
        if is_empty_prompt_tokens(&prompt_tokens, target_text_len) {
            return Ok(None);
        }

        let effective_max_len = compute_prefill_effective_max_len(
            prefill_len,
            target_text_len,
            cfg,
            self.rope.max_seq,
            ext_lm.as_deref().map(|lm| lm.max_seq()),
        )?;
        let total_max_seq = (prefill_len + effective_max_len + 2).min(self.rope.max_seq);

        let (mut base_kv, mut res_kv) = if ext_lm.is_some() {
            (KvCache::new(0, kv_dim, 1), KvCache::new(0, kv_dim, 1))
        } else {
            (
                KvCache::new(self.dims.base_lm_layers, kv_dim, total_max_seq),
                KvCache::new(self.dims.residual_lm_layers, kv_dim, total_max_seq),
            )
        };
        let cpu = self.cpu_backend(pool, arena);

        let scale_emb = if self.dims.use_mup {
            self.dims.scale_emb
        } else {
            1.0f32
        };
        let mut hidden = vec![0.0f32; prefill_len * h];
        for (idx, &tok) in prompt_tokens.iter().enumerate() {
            self.embed_tokens.lookup_clamped_scaled(
                tok as usize,
                scale_emb,
                &mut hidden[idx * h..(idx + 1) * h],
            );
        }

        let mut prompt_feat_embeds = vec![0.0f32; audio_prompt_len * h];
        let mut prefix_cond = vec![0.0f32; pd];
        if let Some(pr) = active_prompt {
            if let Some(cached) = pr
                .cached_feat_embeds
                .as_ref()
                .filter(|c| c.len() == audio_prompt_len * h)
            {
                prompt_feat_embeds.copy_from_slice(cached);
                hidden[text_prefill_len * h..prefill_len * h].copy_from_slice(cached);
            } else {
                for (a, patch) in pr.prompt_patches.iter().enumerate() {
                    if patch.len() != pd {
                        return Err(TtsError::InvalidArgument(format!(
                            "VoxCPM prompt patch dim mismatch: got {}, expected {pd}",
                            patch.len()
                        )));
                    }
                    let feat_dst = &mut prompt_feat_embeds[a * h..(a + 1) * h];
                    let mut enc_ctx = EncodePatchesCtx {
                        pool,
                        arena,
                        perf_hint: prefill_hint,
                        enc_seq: &mut *ctx.enc_seq,
                        enc_cls: &mut [],
                        scratch: &mut *ctx.scratch,
                    };
                    self.encode_single_patch(&mut enc_ctx, patch, feat_dst, cancel)?;
                    let pos_idx = text_prefill_len + a;
                    hidden[pos_idx * h..(pos_idx + 1) * h].copy_from_slice(feat_dst);
                }
            }
            if let Some(last_p) = pr.prompt_patches.last() {
                prefix_cond.copy_from_slice(last_p);
            }
        }

        if let Some(ext_lm) = ext_lm.as_deref_mut() {
            let hd = self.dims.head_dim;
            let mut rope_cos_buf = vec![0.0f32; prefill_len * hd];
            let mut rope_sin_buf = vec![0.0f32; prefill_len * hd];
            for pos_idx in 0..prefill_len {
                self.rope.fill_cos_sin_full(
                    pos_idx,
                    &mut rope_cos_buf[pos_idx * hd..(pos_idx + 1) * hd],
                    &mut rope_sin_buf[pos_idx * hd..(pos_idx + 1) * hd],
                );
            }
            let mut prefill_out = vec![0.0f32; prefill_len * h];
            ext_lm.prefill_base(
                &hidden,
                0,
                prefill_len,
                &rope_cos_buf,
                &rope_sin_buf,
                prefill_hint,
                &mut prefill_out,
                cancel,
            )?;
            hidden.copy_from_slice(&prefill_out);
        } else {
            let base_lm = self.base_lm.as_ref().ok_or_else(|| {
                TtsError::InvalidArgument(
                    "VoxCPM CPU base_lm missing (disable FullHtpVox2 for batched mode)".into(),
                )
            })?;
            base_lm.forward_prefill_causal(
                &cpu,
                &self.rope,
                &mut hidden,
                &mut base_kv,
                ctx.scratch,
                cancel,
            )?;
        }

        // Apply FSQ ONLY on audio prompt positions (`text_prefill_len..prefill_len`), matching:
        // `enc_outputs = fsq_layer(enc_outputs) * feat_mask + enc_outputs * text_mask`
        if audio_prompt_len > 0 {
            let mut fsq_out = vec![0.0f32; h];
            for a in 0..audio_prompt_len {
                let pos_idx = text_prefill_len + a;
                let row = &mut hidden[pos_idx * h..(pos_idx + 1) * h];
                self.fsq_layer
                    .forward_one(&cpu, row, ctx.fsq_latent, &mut fsq_out);
                row.copy_from_slice(&fsq_out);
            }
        }
        let lm_hidden = hidden[(prefill_len - 1) * h..prefill_len * h].to_vec();

        // Residual LM prefill:
        // - VoxCPM2: `fusion_concat_proj(cat(enc_outputs, feat_mask * feat_embed))`
        // - VoxCPM 1.5: `enc_outputs + feat_mask * feat_embed`
        if let Some(fusion_proj) = self.fusion_concat_proj.as_ref() {
            let mut cat_buf = vec![0.0f32; prefill_len * 2 * h];
            for pos_idx in 0..prefill_len {
                let dst = &mut cat_buf[pos_idx * 2 * h..(pos_idx + 1) * 2 * h];
                dst[..h].copy_from_slice(&hidden[pos_idx * h..(pos_idx + 1) * h]);
                if pos_idx >= text_prefill_len {
                    let a = pos_idx - text_prefill_len;
                    dst[h..2 * h].copy_from_slice(&prompt_feat_embeds[a * h..(a + 1) * h]);
                }
            }
            fusion_proj.forward(&cpu, prefill_len, &cat_buf, &mut hidden);
        } else if audio_prompt_len > 0 {
            for a in 0..audio_prompt_len {
                let pos_idx = text_prefill_len + a;
                let row = &mut hidden[pos_idx * h..(pos_idx + 1) * h];
                let feat = &prompt_feat_embeds[a * h..(a + 1) * h];
                for j in 0..h {
                    row[j] += feat[j];
                }
            }
        }
        if let Some(ext_lm) = ext_lm {
            let mut prefill_out = vec![0.0f32; prefill_len * h];
            ext_lm.prefill_res(
                &hidden,
                0,
                prefill_len,
                prefill_hint,
                &mut prefill_out,
                cancel,
            )?;
            hidden.copy_from_slice(&prefill_out);
        } else {
            let residual_lm = self.residual_lm.as_ref().ok_or_else(|| {
                TtsError::InvalidArgument(
                    "VoxCPM CPU residual_lm missing (disable FullHtpVox2 for batched mode)".into(),
                )
            })?;
            residual_lm.forward_prefill_causal(
                &cpu,
                &self.rope,
                &mut hidden,
                &mut res_kv,
                ctx.scratch,
                cancel,
            )?;
        }
        let res_hidden = hidden[(prefill_len - 1) * h..prefill_len * h].to_vec();

        Ok(Some(PrefilledSentence {
            target_text_len,
            prefill_len,
            effective_max_len,
            base_kv,
            res_kv,
            lm_hidden,
            res_hidden,
            prefix_cond,
        }))
    }

}

/// Minimum decode slots preserved when adding a delivery control tag on a static HTP LM KV window.
pub(crate) const MIN_HTP_CONTROL_DECODE_HEADROOM: usize = 64;

/// Encode `({control})` + spoken `sentence` tokens for a VoxCPM2 reference-isolated prefill,
/// dynamically shrinking or dropping `control_tokens` on static HTP LM windows (`ext_lm_max_seq`)
/// so manual, saved-clone, AutoProsody, and batch control prefixes can never overflow prefill or
/// starve decode headroom (`>= 64` slots).
pub(crate) fn resolve_ref_controlled_prompt_tokens(
    tokenizer: &VoxCpmTokenizer,
    ref_len: usize,
    sentence: &str,
    style_control: Option<&str>,
    rope_max_seq: usize,
    ext_lm_max_seq: Option<usize>,
) -> (Vec<u32>, Vec<u32>, usize) {
    let Some(raw) = style_control else {
        let (target_tokens, target_text_len) = tokenizer.encode_tts_prompt(sentence);
        return (Vec::new(), target_tokens, target_text_len);
    };
    let (after_tokens, after_text_len) = tokenizer.encode_tts_prompt_after_control(sentence);
    let base_budget = match ext_lm_max_seq {
        Some(m) if m <= 256 => voice_models::style::MAX_COMPACT_DELIVERY_PROMPT_TOKENS,
        _ => voice_models::style::MAX_CONTROL_PROMPT_TOKENS,
    };
    let effective_budget = match ext_lm_max_seq {
        Some(max_seq) => {
            let limit = max_seq.min(rope_max_seq);
            let reserved = ref_len
                .saturating_add(2)
                .saturating_add(after_tokens.len())
                .saturating_add(MIN_HTP_CONTROL_DECODE_HEADROOM);
            base_budget.min(limit.saturating_sub(reserved))
        }
        None => base_budget,
    };
    let control_tokens = tokenizer.encode_control_tag_with_budget(raw, effective_budget);
    if control_tokens.is_empty() {
        let (target_tokens, target_text_len) = tokenizer.encode_tts_prompt(sentence);
        (Vec::new(), target_tokens, target_text_len)
    } else {
        (control_tokens, after_tokens, after_text_len)
    }
}

/// Encode cold-start (no `active_prompt`) text tokens for VoxCPM.
///
/// On VoxCPM2 (`is_v2 == true`), when `style_control` sanitizes and tokenizes to non-empty
/// control tokens, formats VoxCPM2's native Voice Design sequence `[({control}), text..., 101]`
/// while returning only the spoken `target_text_len` so `effective_max_len` and badcase ratios
/// are never inflated by control tokens.
pub(crate) fn encode_cold_start_prompt_tokens(
    tokenizer: &VoxCpmTokenizer,
    is_v2: bool,
    sentence: &str,
    style_control: Option<&str>,
) -> (Vec<u32>, usize) {
    if is_v2 {
        if let Some(raw) = style_control {
            let control_tokens = tokenizer.encode_control_tag(raw);
            if !control_tokens.is_empty() {
                let (target_tokens, target_text_len) =
                    tokenizer.encode_tts_prompt_after_control(sentence);
                let mut prompt_tokens =
                    Vec::with_capacity(control_tokens.len() + target_tokens.len());
                prompt_tokens.extend_from_slice(&control_tokens);
                prompt_tokens.extend_from_slice(&target_tokens);
                return (prompt_tokens, target_text_len);
            }
        }
    }
    tokenizer.encode_tts_prompt(sentence)
}

/// Validate `prefill_len` against both CPU RoPE (`rope_max_seq`) and optional HTP static KV
/// (`ext_lm_max_seq`), guaranteeing `prefill_len + 1 < max_seq`, and compute `effective_max_len`
/// from `target_text_len` (excluding control/ref prefix tokens).
pub(crate) fn compute_prefill_effective_max_len(
    prefill_len: usize,
    target_text_len: usize,
    cfg: &VoxCpmGenerateConfig,
    rope_max_seq: usize,
    ext_lm_max_seq: Option<usize>,
) -> Result<usize, TtsError> {
    let cap =
        ((target_text_len.max(1) as f32) * cfg.retry_badcase_ratio_threshold + 10.0) as usize;
    let base = cap.min(cfg.max_len).max(cfg.min_len + 1);
    if let Some(max_seq) = ext_lm_max_seq {
        let limit = max_seq.min(rope_max_seq);
        if prefill_len + 1 >= limit {
            return Err(TtsError::InvalidArgument(format!(
                "VoxCPM HTP LM prefill_len={prefill_len} exceeds static KV max_seq={limit}"
            )));
        }
        return Ok(base.min(limit - prefill_len));
    }
    if prefill_len + 1 >= rope_max_seq {
        return Err(TtsError::InvalidArgument(format!(
            "VoxCPM prefill_len={prefill_len} exceeds RoPE max_seq={rope_max_seq}"
        )));
    }
    Ok(base.min(rope_max_seq - prefill_len))
}


/// Guard against empty target text where `encode_tts_prompt` still appends `VOXCPM15_AUDIO_START_TOKEN`.
#[inline]
pub(crate) fn is_empty_prompt_tokens(target_tokens: &[u32], target_text_len: usize) -> bool {
    target_text_len == 0 || target_tokens.is_empty()
}
