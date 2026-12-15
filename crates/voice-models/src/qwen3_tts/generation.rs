//! Execute Qwen waves on one pool. Policy is pure and lives in policy.rs.
//! The decoder runs inline. Its time and the downstream wait are distinct.
use super::*;

struct EmitCtx<'a, E> {
    decoder: DecoderSession<'a, CodeFrames>,
    pool: &'a ClusterThreadPool,
    adpf: &'a Option<AdpfHintSession>,
    cancel: &'a CancelToken,
    eco_mask_len: usize,
    voc_threads: usize,
    rate: f32,
    apply_sonic: bool,
    silence_buf: &'a [f32],
    t_wall: Instant,
    silence_trimmer: StreamingSilenceTrimmer,
    stream_scaler: SonicStreamScaler,
    has_active_sentence: bool,
    sonic: StageTimer,
    controller: WatermarkController,
    code2wav_ms: f64,
    emit_wait_ms: f64,
    ttfa_ms: Option<f64>,
    first_pcm_ms_plus_one: u64,
    total_samples: u64,
    on_pcm_chunk: E,
}

impl<E: FnMut(&[f32]) -> Result<(), TtsError>> EmitCtx<'_, E> {
    fn flush_sentence_tail(&mut self) -> Result<(), TtsError> {
        let trimmed_tail = self.silence_trimmer.flush();
        let tail = if self.apply_sonic {
            let mut s = self
                .sonic
                .measure(|| self.stream_scaler.push(&trimmed_tail, self.rate));
            s.extend_from_slice(&self.sonic.measure(|| self.stream_scaler.flush(self.rate)));
            s
        } else {
            trimmed_tail
        };
        self.silence_trimmer.reset();
        self.stream_scaler.reset();
        self.has_active_sentence = false;
        if !tail.is_empty() {
            (self.on_pcm_chunk)(&tail)?;
            self.total_samples += tail.len() as u64;
            if self.ttfa_ms.is_none() {
                let ms = self.t_wall.elapsed().as_secs_f64() * 1000.0;
                self.ttfa_ms = Some(ms);
                self.first_pcm_ms_plus_one = (ms as u64) + 1;
            }
        }
        Ok(())
    }

    /// Immediately flush the current sentence's trimmer + Sonic tail as soon as its final frames
    /// have been decoded, so downstream playback never waits for the next sentence's prefill.
    fn finish_sentence(&mut self) -> Result<(), TtsError> {
        if !self.has_active_sentence {
            return Ok(());
        }
        if self.cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        let t_emit = Instant::now();
        self.pool.set_spin_iters(0);
        let res = self.flush_sentence_tail();
        self.pool.set_spin_iters(12_000);
        self.emit_wait_ms += t_emit.elapsed().as_secs_f64() * 1000.0;
        res
    }

    fn decode_and_emit(
        &mut self,
        frames: &[[u16; NUM_CODEBOOKS]],
        emitted: &mut usize,
        prepend_silence: usize,
        eco_mode: bool,
        level: ThermalLevel,
    ) -> Result<(), TtsError> {
        let total = frames.len();
        if total <= *emitted {
            return Ok(());
        }
        const MAX_STATEFUL_DISPATCH: usize = 24;
        let mut first_sub = true;
        while *emitted < total {
            if self.cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            let start = *emitted;
            let end = (start + MAX_STATEFUL_DISPATCH).min(total);
            let chunk_frames = &frames[start..end];
            if start == 0 {
                self.decoder.reset();
            }

            let headroom = query_thermal_headroom(10);
            let hot = headroom.is_some_and(|h| h.is_hot());
            let max_t = thermal_max_threads(level, hot);
            let c2w_cap = if eco_mode {
                self.eco_mask_len.clamp(1, self.voc_threads).min(max_t)
            } else {
                self.voc_threads.min(max_t)
            };

            let t_c2w = Instant::now();
            let raw_pcm = {
                let _c2w_guard = self.pool.scoped_worker_cap(c2w_cap);
                self.decoder
                    .decode(chunk_frames, chunk_frames.len(), self.pool, self.cancel)?
            };
            let elapsed_c2w = t_c2w.elapsed();
            let elapsed_c2w_ms = elapsed_c2w.as_secs_f64() * 1000.0;
            self.code2wav_ms += elapsed_c2w_ms;
            self.controller
                .observe_c2w(chunk_frames.len(), elapsed_c2w_ms);
            if let Some(ref hint) = self.adpf {
                hint.report_actual(elapsed_c2w);
            }

            if self.cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }

            // Enter 0-spin sleep mode during `on_pcm_chunk` so if M9 `PcmBudget` blocks on
            // backpressure, all pool workers park immediately at 0% CPU (Burst-and-Sleep)!
            let t_emit = Instant::now();
            self.pool.set_spin_iters(0);
            let emit_res: Result<(), TtsError> = (|| {
                let prep = if first_sub { prepend_silence } else { 0 };
                let starting_new_sentence = start == 0 && self.has_active_sentence;
                if starting_new_sentence {
                    self.flush_sentence_tail()?;
                }
                if prep > 0 {
                    if !starting_new_sentence {
                        self.flush_sentence_tail()?;
                    }
                    let s_len = prep.min(self.silence_buf.len());
                    if s_len > 0 {
                        (self.on_pcm_chunk)(&self.silence_buf[..s_len])?;
                        self.total_samples += s_len as u64;
                    }
                }
                self.has_active_sentence = true;

                let trimmed_pcm = self.silence_trimmer.push(&raw_pcm);
                let final_pcm = if self.apply_sonic {
                    self.sonic
                        .measure(|| self.stream_scaler.push(&trimmed_pcm, self.rate))
                } else {
                    trimmed_pcm
                };

                if !final_pcm.is_empty() {
                    (self.on_pcm_chunk)(&final_pcm)?;
                    self.total_samples += final_pcm.len() as u64;
                    if self.ttfa_ms.is_none() {
                        let ms = self.t_wall.elapsed().as_secs_f64() * 1000.0;
                        self.ttfa_ms = Some(ms);
                        self.first_pcm_ms_plus_one = (ms as u64) + 1;
                    }
                }
                Ok(())
            })();
            self.pool.set_spin_iters(12_000);
            self.emit_wait_ms += t_emit.elapsed().as_secs_f64() * 1000.0;
            emit_res?;

            *emitted = end;
            first_sub = false;
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_audiobook<E>(
    ar: &Qwen3ArEngine<'_>,
    c2w: &Code2WavDecoder<'_>,
    factory: Option<&DecoderFactory<CodeFrames>>,
    profile: &DeviceProfile,
    thermal_status: Option<&AtomicU8>,
    opts: &ParagraphSynthOptions,
    cancel: &CancelToken,
    on_pcm_chunk: E,
) -> Result<ParagraphSynthStats, TtsError>
where
    E: FnMut(&[f32]) -> Result<(), TtsError> + Send,
{
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }

    let (sentences, sentence_breaks): (Vec<String>, Vec<crate::text_frontend::BreakKind>) =
        if opts.force_single_sentence {
            let trimmed = opts.text.trim();
            if trimmed.is_empty() {
                (Vec::new(), Vec::new())
            } else {
                (vec![trimmed.to_string()], vec![crate::text_frontend::BreakKind::End])
            }
        } else {
            let parts = StageTimer::new(Stage::Frontend, "cpu")
                .measure(|| crate::text_frontend::split_with_ranges(&opts.text));
            let mut texts = Vec::with_capacity(parts.len());
            let mut breaks = Vec::with_capacity(parts.len());
            for part in parts {
                texts.push(part.spoken);
                breaks.push(part.break_after);
            }
            (texts, breaks)
        };
    if sentences.is_empty() {
        return Ok(ParagraphSynthStats::default());
    }

    let live_level = || {
        thermal_status.map_or(opts.thermal, |status| {
            ThermalLevel::from(status.load(Ordering::Acquire))
        })
    };
    let remaining_init = sentences.len().saturating_sub(1);
    let batch_limit = |level, count| {
        let auto = select_batch_size(profile, level, count);
        let cap = if level >= ThermalLevel::Moderate {
            auto
        } else {
            count.clamp(1, MAX_AR_BATCH_SIZE)
        };
        opts.batch_size_override.unwrap_or(auto).clamp(1, cap)
    };
    let batch_size = batch_limit(live_level(), remaining_init);

    // Cooperative 2-guardrail masks intersected with live OS `Cpus_allowed`:
    // 1. `full_mask`: all non-LITTLE big cores (for ultra-low TTFA & Code2Wav burst)
    // 2. `eco_mask`: high-efficiency Perf cluster (for cool Cruise Batch / thermal headroom)
    let full_mask = profile.cooperative_mask(false);
    let eco_mask = profile.cooperative_mask(true);
    let initial_level = live_level();
    let physical_big_cap = profile.all_non_little_cores().len().clamp(1, 8);
    let max_pool_threads = opts
        .vocoder_threads_override
        .or(opts.ar_b1_threads_override)
        .unwrap_or(physical_big_cap)
        .clamp(1, physical_big_cap);
    let pool_threads = max_pool_threads.min(thermal_max_threads(initial_level, false));

    let ar_b1_default = if physical_big_cap <= 4 {
        physical_big_cap
    } else {
        select_ar_threads_for_batch(profile, initial_level, 1)
    };
    let ar_b1_threads = opts
        .ar_b1_threads_override
        .unwrap_or(usize::MAX)
        .clamp(1, ar_b1_default.min(pool_threads));
    let ar_batch_threads = opts.ar_batch_threads_override.unwrap_or(usize::MAX).clamp(
        1,
        select_ar_threads_for_batch(profile, initial_level, batch_size.max(2)).min(pool_threads),
    );
    let voc_threads = opts
        .vocoder_threads_override
        .unwrap_or(pool_threads)
        .clamp(1, pool_threads);

    // Cold start S1 always runs on Full Big cores (for minimum TTFA & rapid runway building),
    // entering Eco Perf-Only only when the device is already warm or once Cruise Batch slack is built.
    let start_eco = initial_level >= ThermalLevel::Moderate
        || query_thermal_headroom(10).is_some_and(|h| h.should_prefer_eco());
    let init_mask = if start_eco { &eco_mask } else { &full_mask };
    if let Some(&slot0) = init_mask.first() {
        if !pin_current_thread_to_mask(&[slot0]) {
            let _ = pin_current_thread_to_mask(init_mask);
        }
    }
    let unified_pool = ClusterThreadPool::with_cluster_mask(
        ClusterRole::AllNonLittle,
        pool_threads,
        init_mask.clone(),
        12_000,
    );

    // Register active worker TIDs with Android ADPF (graceful no-op on host / API < 33).
    // Automatically closed when dropped at the end of synthesis or cancellation.
    let mut adpf_session = AdpfHintSession::try_new(
        &unified_pool.worker_tids_with_caller(),
        Duration::from_millis(120),
    );

    let rate = opts.speech_rate.clamp(0.5, 2.5);
    let apply_sonic = (rate - 1.0).abs() >= 1e-3;
    let use_typed_pauses = opts.inter_sentence_pause_ms == INTER_SENTENCE_PAUSE_MS;
    let pause_samples_for_idx = |sent_idx: usize| -> usize {
        if sent_idx == 0 {
            return 0;
        }
        let base_ms = if use_typed_pauses {
            sentence_breaks
                .get(sent_idx - 1)
                .map_or(opts.inter_sentence_pause_ms, |b| b.default_pause_ms() as usize)
        } else {
            opts.inter_sentence_pause_ms
        };
        let scaled = scale_pause_ms(base_ms, rate);
        (AUDIO_SAMPLE_RATE as usize * scaled) / 1000
    };
    let max_pause_samples = (1..sentences.len())
        .map(&pause_samples_for_idx)
        .max()
        .unwrap_or(0);
    let silence_buf = if max_pause_samples > 0 {
        vec![0.0f32; max_pause_samples]
    } else {
        Vec::new()
    };

    let make_ar_cfg = |s_idx: usize, sentence: &str| -> ArGenerateConfig {
        let char_count = sentence.chars().count().max(1);
        let max_frames = opts
            .max_frames_per_sentence
            .unwrap_or_else(|| (char_count * 6 + 48).clamp(32, 320));
        ArGenerateConfig {
            text: sentence.to_string(),
            speaker: opts.speaker.clone(),
            language: opts.language.clone(),
            max_frames,
            do_sample: opts.do_sample,
            subtalker_do_sample: opts.subtalker_do_sample,
            temperature: opts.temperature,
            top_k: opts.top_k,
            top_p: opts.top_p,
            subtalker_temperature: opts.subtalker_temperature,
            subtalker_top_k: opts.subtalker_top_k,
            subtalker_top_p: opts.subtalker_top_p,
            seed: opts.seed.wrapping_add(s_idx as u64),
            ..Default::default()
        }
    };

    let t_wall = Instant::now();
    let mut ctx = EmitCtx {
        decoder: DecoderSession::new(
            factory,
            || Box::new(Code2WavStage::new(c2w)),
            c2w.dims.total_upsample_rate,
            Stage::Code2Wav,
        )?,
        pool: &unified_pool,
        adpf: &adpf_session,
        cancel,
        eco_mask_len: eco_mask.len(),
        voc_threads,
        rate,
        apply_sonic,
        silence_buf: &silence_buf,
        t_wall,
        silence_trimmer: StreamingSilenceTrimmer::new(AUDIO_SAMPLE_RATE as usize),
        stream_scaler: SonicStreamScaler::new(AUDIO_SAMPLE_RATE as usize),
        has_active_sentence: false,
        sonic: StageTimer::new(Stage::Sonic, "cpu"),
        controller: WatermarkController::default(),
        code2wav_ms: 0.0,
        emit_wait_ms: 0.0,
        ttfa_ms: None,
        first_pcm_ms_plus_one: 0,
        total_samples: 0,
        on_pcm_chunk,
    };
    let mut active_eco_mode = start_eco;

    let mut per_sentence_frames = Vec::with_capacity(sentences.len());
    let mut per_sentence_eos = Vec::with_capacity(sentences.len());

    // --- Phase 1: Stream S1 at B = 1 on unified pool for ultra-low TTFA ---
    let t_s1 = Instant::now();
    let c2w_before_s1 = ctx.code2wav_ms;
    let emit_before_s1 = ctx.emit_wait_ms;
    let s1_cfg = make_ar_cfg(0, &sentences[0]);
    let mut s1_all_frames: Vec<[u16; NUM_CODEBOOKS]> = Vec::with_capacity(s1_cfg.max_frames);
    let mut s1_emitted = 0usize;

    let s1_out = {
        let s1_ar_cap = ar_b1_threads.min(thermal_max_threads(live_level(), false));
        let _ar_guard = unified_pool.scoped_worker_cap(s1_ar_cap);
        ar.generate_codes_with_thermal(&unified_pool, &s1_cfg, Some(cancel), thermal_status, |frame| {
            s1_all_frames.push(frame);
            let pending = s1_all_frames.len() - s1_emitted;
            let threshold = stream_chunk_threshold(s1_emitted, true, false, rate);
            if pending >= threshold {
                ctx.decode_and_emit(
                    &s1_all_frames,
                    &mut s1_emitted,
                    0,
                    active_eco_mode,
                    live_level(),
                )?;
            }
            Ok(())
        })?
    };
    ctx.decode_and_emit(
        &s1_all_frames,
        &mut s1_emitted,
        0,
        active_eco_mode,
        live_level(),
    )?;
    ctx.finish_sentence()?;
    let s1_c2w_ms = ctx.code2wav_ms - c2w_before_s1;
    let s1_emit_ms = ctx.emit_wait_ms - emit_before_s1;
    let s1_ms = (t_s1.elapsed().as_secs_f64() * 1000.0 - s1_c2w_ms - s1_emit_ms).max(0.0);
    let s1_frames = s1_out.frames.len();
    ctx.controller.observe_b1(s1_frames, s1_ms);
    per_sentence_frames.push(s1_frames);
    per_sentence_eos.push(s1_out.stopped_by_eos);

    // --- Phase 2: Closed-Loop Watermark Controlled Body (B=1 Build-Runway <-> Perf-Eco Batch=4) ---
    let mut batch_ar_ms = 0.0f64;
    let mut batch_frames = 0usize;

    if sentences.len() > 1 {
        let t_phase2 = Instant::now();
        let c2w_before_p2 = ctx.code2wav_ms;
        let emit_before_p2 = ctx.emit_wait_ms;
        let mut sent_offset = 1usize;

        while sent_offset < sentences.len() {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            let level = live_level();
            let headroom = query_thermal_headroom(10);
            let headroom_eco = headroom.is_some_and(|h| h.should_prefer_eco());
            let headroom_hot = headroom.is_some_and(|h| h.is_hot());
            let remaining = sentences.len() - sent_offset;
            let max_b = batch_limit(level, remaining);

            // Re-evaluate live OS `Cpus_allowed` before each wave so screen-off cpuset shifts
            // (`0-7 -> 0-3`) are absorbed cleanly without fighting the kernel!
            let total_lead = estimated_lead_sec(
                ctx.total_samples,
                ctx.first_pcm_ms_plus_one,
                t_wall.elapsed().as_millis() as u64,
            );
            let next_chars = sentences[sent_offset].chars().count();
            let decision = if opts.batch_size_override.is_some() {
                WaveDecision {
                    batch_size: max_b,
                    eco_perf_only: opts.eco_cool_mode
                        || headroom_eco
                        || level >= ThermalLevel::Moderate
                        || max_b >= 2,
                }
            } else {
                ctx.controller.decide_wave(
                    total_lead,
                    next_chars,
                    rate,
                    max_b,
                    remaining,
                    level,
                    headroom_eco,
                    headroom_hot,
                )
            };

            let desired_mask = profile.cooperative_mask(decision.eco_perf_only);
            if decision.eco_perf_only != active_eco_mode {
                active_eco_mode = decision.eco_perf_only;
            }
            unified_pool.update_affinity_mask(&desired_mask);

            let wave_start = sent_offset;
            let eff_batch = decision.batch_size.clamp(1, remaining);
            let chunk = &sentences[sent_offset..sent_offset + eff_batch];
            let batch_cfgs: Vec<ArGenerateConfig> = chunk
                .iter()
                .enumerate()
                .map(|(i, s)| make_ar_cfg(sent_offset + i, s))
                .collect();
            sent_offset += chunk.len();

            if batch_cfgs.len() == 1 {
                let t_b1 = Instant::now();
                let c2w_b1_start = ctx.code2wav_ms;
                let emit_b1_start = ctx.emit_wait_ms;
                let cfg = &batch_cfgs[0];
                let item_pause = pause_samples_for_idx(wave_start);
                let mut all_f: Vec<[u16; NUM_CODEBOOKS]> = Vec::with_capacity(cfg.max_frames);
                let mut emitted = 0usize;
                let mut sent_pause = false;
                let b1_cap = ar_b1_threads
                    .min(desired_mask.len().max(1))
                    .min(thermal_max_threads(level, headroom_hot));
                let out = {
                    let _ar_guard = unified_pool.scoped_worker_cap(b1_cap);
                    ar.generate_codes_with_thermal(
                        &unified_pool,
                        cfg,
                        Some(cancel),
                        thermal_status,
                        |frame| {
                        all_f.push(frame);
                        let pending = all_f.len() - emitted;
                        let threshold = stream_chunk_threshold(emitted, false, false, rate);
                        if pending >= threshold {
                            let p = if !sent_pause {
                                sent_pause = true;
                                item_pause
                            } else {
                                0
                            };
                            ctx.decode_and_emit(
                                &all_f,
                                &mut emitted,
                                p,
                                active_eco_mode,
                                live_level(),
                            )?;
                        }
                        Ok(())
                    })?
                };
                if emitted < all_f.len() {
                    let p = if !sent_pause { item_pause } else { 0 };
                    ctx.decode_and_emit(&all_f, &mut emitted, p, active_eco_mode, live_level())?;
                }
                ctx.finish_sentence()?;
                let b1_ar_ms = (t_b1.elapsed().as_secs_f64() * 1000.0
                    - (ctx.code2wav_ms - c2w_b1_start)
                    - (ctx.emit_wait_ms - emit_b1_start))
                    .max(0.0);
                let n = out.frames.len();
                ctx.controller.observe_b1(n, b1_ar_ms);
                per_sentence_frames.push(n);
                per_sentence_eos.push(out.stopped_by_eos);
                batch_frames += n;
            } else {
                let t_b4 = Instant::now();
                let c2w_b4_start = ctx.code2wav_ms;
                let emit_b4_start = ctx.emit_wait_ms;
                let blen = batch_cfgs.len();
                let mut lane_bufs: Vec<Vec<[u16; NUM_CODEBOOKS]>> = (0..blen)
                    .map(|i| Vec::with_capacity(batch_cfgs[i].max_frames))
                    .collect();
                let mut lane_emitted = vec![0usize; blen];
                let mut lane_pause_sent = vec![false; blen];
                let mut lane_done = vec![false; blen];
                let mut next_emit = 0usize;

                let b4_cap = ar_batch_threads
                    .min(desired_mask.len().max(1))
                    .min(thermal_max_threads(level, headroom_hot));
                let outs = {
                    let _ar_guard = unified_pool.scoped_worker_cap(b4_cap);
                    ar.generate_codes_batch_with_thermal(
                        &unified_pool,
                        &batch_cfgs,
                        Some(cancel),
                        thermal_status,
                        |ev| match ev {
                            BatchStreamEvent::Frame(lane_idx, frame) => {
                                lane_bufs[lane_idx].push(frame);
                                if lane_idx == next_emit {
                                    let emitted = lane_emitted[lane_idx];
                                    let pending = lane_bufs[lane_idx].len() - emitted;
                                    let threshold =
                                        stream_chunk_threshold(emitted, false, true, rate);
                                    if pending >= threshold {
                                        let p = if !lane_pause_sent[lane_idx] {
                                            lane_pause_sent[lane_idx] = true;
                                            pause_samples_for_idx(wave_start + lane_idx)
                                        } else {
                                            0
                                        };
                                        ctx.decode_and_emit(
                                            &lane_bufs[lane_idx],
                                            &mut lane_emitted[lane_idx],
                                            p,
                                            active_eco_mode,
                                            live_level(),
                                        )?;
                                    }
                                }
                                Ok(())
                            }
                            BatchStreamEvent::LaneComplete(lane_idx, _) => {
                                lane_done[lane_idx] = true;
                                while next_emit < blen && lane_done[next_emit] {
                                    if lane_emitted[next_emit] < lane_bufs[next_emit].len() {
                                        let p = if !lane_pause_sent[next_emit] {
                                            lane_pause_sent[next_emit] = true;
                                            pause_samples_for_idx(wave_start + next_emit)
                                        } else {
                                            0
                                        };
                                        ctx.decode_and_emit(
                                            &lane_bufs[next_emit],
                                            &mut lane_emitted[next_emit],
                                            p,
                                            active_eco_mode,
                                            live_level(),
                                        )?;
                                    }
                                    ctx.finish_sentence()?;
                                    next_emit += 1;
                                }
                                if next_emit < blen {
                                    let cur = next_emit;
                                    let pending = lane_bufs[cur].len() - lane_emitted[cur];
                                    let threshold = stream_chunk_threshold(
                                        lane_emitted[cur],
                                        false,
                                        true,
                                        rate,
                                    );
                                    if pending >= threshold {
                                        let p = if !lane_pause_sent[cur] {
                                            lane_pause_sent[cur] = true;
                                            pause_samples_for_idx(wave_start + cur)
                                        } else {
                                            0
                                        };
                                        ctx.decode_and_emit(
                                            &lane_bufs[cur],
                                            &mut lane_emitted[cur],
                                            p,
                                            active_eco_mode,
                                            live_level(),
                                        )?;
                                    }
                                }
                                Ok(())
                            }
                        },
                    )?
                };
                let b4_ar_ms = (t_b4.elapsed().as_secs_f64() * 1000.0
                    - (ctx.code2wav_ms - c2w_b4_start)
                    - (ctx.emit_wait_ms - emit_b4_start))
                    .max(0.0);
                let max_lane_frames = outs.iter().map(|o| o.frames.len()).max().unwrap_or(0);
                ctx.controller.observe_b4_lane(max_lane_frames, b4_ar_ms);

                for out in outs {
                    batch_frames += out.frames.len();
                    per_sentence_frames.push(out.frames.len());
                    per_sentence_eos.push(out.stopped_by_eos);
                }
            }
        }
        batch_ar_ms = (t_phase2.elapsed().as_secs_f64() * 1000.0
            - (ctx.code2wav_ms - c2w_before_p2)
            - (ctx.emit_wait_ms - emit_before_p2))
            .max(0.0);
    }

    // Defensive final flush if any active sentence tail remains un-flushed.
    if !cancel.is_cancelled() && ctx.has_active_sentence {
        ctx.finish_sentence()?;
    }

    let code2wav_ms = ctx.code2wav_ms;
    let ttfa_ms = ctx.ttfa_ms;
    let total_samples = ctx.total_samples;
    drop(ctx);
    let _ = adpf_session.take();
    drop(unified_pool);

    let wall_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
    let audio_sec = (total_samples as f64) / (AUDIO_SAMPLE_RATE as f64);
    let rtf = if audio_sec > 1e-6 {
        wall_ms / (audio_sec * 1000.0)
    } else {
        0.0
    };

    Ok(ParagraphSynthStats {
        sentences: sentences.len(),
        sentence_texts: sentences,
        batch_size,
        ar_b1_threads,
        ar_batch_threads,
        vocoder_threads: voc_threads,
        s1_frames,
        batch_frames,
        total_frames: s1_frames + batch_frames,
        per_sentence_frames,
        per_sentence_eos,
        ttfa_ms: ttfa_ms.unwrap_or(wall_ms),
        s1_ms,
        batch_ar_ms,
        code2wav_ms,
        wall_ms,
        audio_sec,
        rtf,
    })
}
