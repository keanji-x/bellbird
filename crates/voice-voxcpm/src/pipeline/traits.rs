//! Service/runtime trait implementations and [`VoxCpmModelFactory`] for [`VoxCpm15Pipeline`].

use std::any::Any;
use std::path::Path;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

use voice_contract::{
    CancelToken, ProsodyControlIntent, SynthesisRequest, ThermalLevel, TtsError, VoiceInfo,
};
use voice_models::text_frontend::ChunkBudget;
use voice_models::voice_store::{is_valid_custom_voice_id, AnchorOrigin, StoredVoiceMeta};
use voice_models::{
    BatchSynthesisPipeline, PcmStream, PipelineDiagnostics, PipelineExecutionInfo,
    StyleControlPipeline, VoiceAnchorStore, VoicePipeline, PUBLIC_SELF_CHECK_TEXT,
};
use voice_runtime::accel::AccelPolicy;
use voice_runtime::package::{ModelArch, QttsContainer};
use voice_runtime::{
    LoadedModel, MemoryFootprint, ModelFactory, ModelLoadRequest, NpuPolicy, ResidencyState,
};

use crate::accel::{resolve_voxcpm_accel_bundle_with_publish, VoxCpmHtpBundle};
use crate::engine::VoxCpm15Engine;

use super::anchor::VoiceAnchorMode;
use super::resident::PreparedVox;
use super::VoxCpm15Pipeline;

/// Canonical BCP-47 primary language codes natively supported by VoxCPM2 (all 30 official languages).
pub const VOXCPM2_SUPPORTED_LANGUAGES: &[&str] = &[
    "zh", "en", "th", "es", "ja", "ko", "de", "fr", "vi", "id", "ar", "ru", "pt", "it", "tr", "pl",
    "nl", "hi", "ms", "tl", "sv", "da", "fi", "no", "el", "he", "sw", "my", "km", "lo",
];

/// Canonical BCP-47 primary language codes natively supported by VoxCPM 1.5.
pub const VOXCPM15_SUPPORTED_LANGUAGES: &[&str] = &["zh", "en"];

impl VoicePipeline for VoxCpm15Pipeline {
    fn output_sample_rate(&self) -> u32 {
        self.output_hz
    }

    fn supported_languages(&self) -> &'static [&'static str] {
        if self.load_stats.dims.is_v2 {
            VOXCPM2_SUPPORTED_LANGUAGES
        } else {
            VOXCPM15_SUPPORTED_LANGUAGES
        }
    }

    fn pipeline_name(&self) -> &'static str {
        if self.load_stats.dims.is_v2 {
            "voxcpm2-48khz-kleidiai"
        } else {
            "voxcpm-1.5-44khz-kleidiai"
        }
    }

    fn list_voices(&self) -> Vec<VoiceInfo> {
        let mut out = self.voices.clone();
        if self.load_stats.dims.is_v2 && self.has_audio_encoder {
            let customs = self.custom_voices.read().unwrap_or_else(|e| e.into_inner());
            for meta in customs.iter() {
                out.push(VoiceInfo {
                    voice_id: meta.voice_id.clone(),
                    display_name: meta.display_name.clone(),
                    language_tag: meta.language_tag.clone(),
                    preview_text: meta.preview_text.clone(),
                });
            }
        }
        out
    }

    fn stream_chunk_budget(&self) -> ChunkBudget {
        let guard = self.prepared.read().unwrap_or_else(|e| e.into_inner());
        let Some(resident) = guard.as_ref() else {
            return ChunkBudget::Standard;
        };
        if resident.borrow_owner().2.is_poisoned() {
            return ChunkBudget::Standard;
        }
        ChunkBudget::for_lm_max_seq(resident.borrow_dependent().external_lm_max_seq())
    }

    fn synthesize_stream(
        &self,
        req: SynthesisRequest,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn PcmStream>, TtsError> {
        self.synthesize_stream_with_intent(
            req,
            ProsodyControlIntent::ManualOverride(None),
            cancel,
            thermal,
        )
    }

    fn synthesize_stream_with_intent(
        &self,
        req: SynthesisRequest,
        intent: ProsodyControlIntent,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn PcmStream>, TtsError> {
        self.synthesize_stream_inner(
            req,
            intent,
            VoiceAnchorMode::LockedVoice,
            cancel,
            thermal,
        )
    }

    fn voice_store(&self) -> Option<&dyn VoiceAnchorStore> {
        Some(self)
    }

    fn style_control(&self) -> Option<&dyn StyleControlPipeline> {
        self.load_stats
            .dims
            .is_v2
            .then_some(self as &dyn StyleControlPipeline)
    }

    fn batch_synthesis(&self) -> Option<&dyn BatchSynthesisPipeline> {
        Some(self)
    }

    fn diagnostics(&self) -> Option<&dyn PipelineDiagnostics> {
        Some(self)
    }
}

impl VoiceAnchorStore for VoxCpm15Pipeline {
    fn supports_voice_cloning(&self) -> bool {
        self.has_audio_encoder
    }

    fn set_voices_dir(&self, dir: &Path) -> Result<(), TtsError> {
        self.set_voices_dir_impl(dir)
    }

    fn list_custom_voices(&self) -> Vec<StoredVoiceMeta> {
        self.custom_voices
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn create_voice_from_pcm(
        &self,
        display_name: &str,
        pcm_i16: &[i16],
        sample_rate: u32,
        language_tag: Option<&str>,
        cancel: &CancelToken,
    ) -> Result<StoredVoiceMeta, TtsError> {
        self.enroll_pcm_anchor(
            super::custom_voices::EnrollPcmRequest {
                display_name,
                pcm_i16,
                sample_rate,
                language_tag,
                origin: AnchorOrigin::Cloned,
                transcript: None,
            },
            cancel,
        )
    }

    fn create_voice_from_style(
        &self,
        display_name: &str,
        control_prompt: &str,
        language_tag: Option<&str>,
        cancel: &CancelToken,
    ) -> Result<StoredVoiceMeta, TtsError> {
        self.create_voice_from_style_entry(display_name, control_prompt, language_tag, cancel)
    }

    fn delete_custom_voice(&self, voice_id: &str) -> Result<bool, TtsError> {
        self.delete_custom_voice_impl(voice_id)
    }

    fn rename_custom_voice(
        &self,
        voice_id: &str,
        display_name: &str,
    ) -> Result<StoredVoiceMeta, TtsError> {
        self.rename_custom_voice_impl(voice_id, display_name)
    }

    fn import_anchor_wav(
        &self,
        wav_bytes: &[u8],
        display_name_override: Option<&str>,
        cancel: &CancelToken,
    ) -> Result<StoredVoiceMeta, TtsError> {
        self.import_anchor_wav_impl(wav_bytes, display_name_override, cancel)
    }

    fn export_anchor_wav(
        &self,
        voice_id: &str,
        include_transcript: bool,
    ) -> Result<Vec<u8>, TtsError> {
        self.export_anchor_wav_impl(voice_id, include_transcript)
    }
}

impl StyleControlPipeline for VoxCpm15Pipeline {
    fn synthesize_stream_with_control(
        &self,
        req: SynthesisRequest,
        control_prompt: Option<String>,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn PcmStream>, TtsError> {
        self.synthesize_stream_with_intent(
            req,
            ProsodyControlIntent::ManualOverride(control_prompt),
            cancel,
            thermal,
        )
    }

    fn synthesize_voice_design_preview(
        &self,
        req: SynthesisRequest,
        control_prompt: String,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn PcmStream>, TtsError> {
        let clean_ctrl = if self.load_stats.dims.is_v2 {
            voice_models::style::sanitize_control_prompt(&control_prompt)
        } else {
            None
        };
        let is_custom = is_valid_custom_voice_id(&req.voice_id);
        let anchor_mode = if clean_ctrl.is_some() && !is_custom {
            VoiceAnchorMode::VoiceDesignPreview
        } else {
            VoiceAnchorMode::LockedVoice
        };
        self.synthesize_stream_inner(
            req,
            ProsodyControlIntent::ManualOverride(clean_ctrl),
            anchor_mode,
            cancel,
            thermal,
        )
    }
}

impl BatchSynthesisPipeline for VoxCpm15Pipeline {
    fn supports_batch4(&self) -> bool {
        if !self.load_stats.dims.is_v2 {
            return false;
        }
        let guard = self.prepared.read().unwrap_or_else(|e| e.into_inner());
        let Some(resident) = guard.as_ref() else {
            return false;
        };
        if resident.borrow_owner().2.is_poisoned() {
            return false;
        }
        let eng = resident.borrow_dependent();
        eng.has_loc_dit_b4() && (!eng.execution_profile().offloads_lm() || eng.has_loc_enc_b4())
    }

    fn synthesize_batch_stream(
        &self,
        sentences: Vec<String>,
        voice_id: String,
        speech_rate: f32,
        control_prompt: Option<String>,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn voice_models::BatchPcmStream>, TtsError> {
        self.synthesize_batch_stream_impl(
            sentences,
            voice_id,
            speech_rate,
            control_prompt,
            cancel,
            thermal,
        )
    }
}

impl PipelineDiagnostics for VoxCpm15Pipeline {
    fn is_htp_active(&self) -> bool {
        let guard = self.prepared.read().unwrap_or_else(|e| e.into_inner());
        let Some(resident) = guard.as_ref() else {
            return false;
        };
        if resident.borrow_owner().2.is_poisoned() {
            return false;
        }
        resident
            .borrow_dependent()
            .execution_profile()
            .uses_accel()
    }

    fn execution_info(&self) -> Option<PipelineExecutionInfo> {
        let guard = self.prepared.read().unwrap_or_else(|e| e.into_inner());
        let resident = guard.as_ref()?;
        let eng = resident.borrow_dependent();
        Some(PipelineExecutionInfo {
            execution_profile: eng.execution_profile().to_string(),
            loc_dit_backend: eng.loc_dit_backend_name().to_string(),
        })
    }

    fn public_self_check(&self, thermal: ThermalLevel) -> Result<Box<dyn PcmStream>, TtsError> {
        if !self.load_stats.dims.is_v2 {
            return Err(TtsError::InvalidModel("self-check requires VoxCPM2".into()));
        }
        self.synthesize_stream_inner(
            SynthesisRequest {
                text: PUBLIC_SELF_CHECK_TEXT.into(),
                voice_id: "voxcpm_default".into(),
                speech_rate: 1.0,
            },
            ProsodyControlIntent::ManualOverride(None),
            VoiceAnchorMode::PublicCheck,
            CancelToken::new(),
            thermal,
        )
    }
}


/// Atomically transition a resident slot to [`ResidencyState::Parked`] only when no worker
/// holds an extra `Arc` clone. Fails fast without modifying `slot` or `residency` if a worker
/// is still active or unwinding.
pub(super) fn take_resident_if_idle<T>(
    prepared: &std::sync::RwLock<Option<Arc<T>>>,
    residency: &AtomicU8,
) -> Result<Option<Arc<T>>, TtsError> {
    let mut slot = prepared.write().unwrap_or_else(|e| e.into_inner());
    if let Some(active) = slot.as_ref() {
        if Arc::strong_count(active) > 1 {
            return Err(TtsError::Internal(
                "VoxCPM worker still active; cannot park NPU".into(),
            ));
        }
    }
    residency.store(ResidencyState::Parked as u8, Ordering::Release);
    Ok(slot.take())
}

impl LoadedModel for VoxCpm15Pipeline {
    fn model_id(&self) -> &str {
        self.container.metadata.model_id.as_str()
    }

    fn arch(&self) -> &str {
        "voxcpm15"
    }

    fn npu_policy(&self) -> NpuPolicy {
        if self.accel_cfg.policy == AccelPolicy::CpuOnly {
            NpuPolicy::CoResident
        } else {
            NpuPolicy::ExclusiveNpu
        }
    }

    fn residency(&self) -> ResidencyState {
        match self.residency.load(Ordering::Acquire) {
            0 => ResidencyState::Active,
            1 => ResidencyState::Parked,
            _ => ResidencyState::Unloaded,
        }
    }

    fn memory_footprint(&self) -> MemoryFootprint {
        MemoryFootprint {
            mmap_bytes: self.container.file_size_bytes() as u64,
            cpu_ram_bytes: self.repack_bytes,
            npu_bytes: 0,
        }
    }

    fn park_npu(&self) -> Result<(), TtsError> {
        let old = {
            let _guard = self.residency_lock.lock().unwrap_or_else(|e| e.into_inner());
            let old = take_resident_if_idle(&self.prepared, &self.residency)?;
            self.residency_epoch.fetch_add(1, Ordering::AcqRel);
            old
        };
        // Drop `PreparedVox` strictly outside `residency_lock` and the `prepared` write lock so
        // all ABI v3 `AccelSubgraphHandle`s close (`voice_accel_close_v3`) and release HTP VTCM/ION/KV
        // while keeping `WeightPackage` mmap, `RepackCache`, and `VoxCpmSharedCache` warm.
        drop(old);
        Ok(())
    }

    fn activate_npu(&self) -> Result<(), TtsError> {
        let epoch = {
            let _guard = self.residency_lock.lock().unwrap_or_else(|e| e.into_inner());
            let slot = self.prepared.read().unwrap_or_else(|e| e.into_inner());
            if slot.is_some() {
                self.residency
                    .store(ResidencyState::Active as u8, Ordering::Release);
                return Ok(());
            }
            self.residency_epoch.load(Ordering::Acquire)
        };
        if self.npu_only {
            super::resident::check_shared_group(&self.npu_reinit_attempts)?;
        }
        let fresh_bundle = if self.load_stats.dims.is_v2 {
            resolve_voxcpm_accel_bundle_with_publish(
                &self.profile,
                &self.cache_dir,
                self.container.model_fingerprint,
                true,
                self.load_stats.dims.dit_mean_mode,
                &self.accel_cfg,
                self.staged_backends.as_deref(),
                false,
            )
        } else {
            VoxCpmHtpBundle::cpu_only()
        };
        if self.npu_only {
            super::resident::check_reopened_bundle(&self.npu_reinit_attempts, &fresh_bundle)?;
        }
        let fresh_health = Arc::clone(&fresh_bundle.health);
        let fresh = PreparedVox::try_new(
            (Arc::clone(&self.container), Arc::clone(&self.repack), fresh_health),
            |(model, cache, _)| {
                VoxCpm15Engine::load_with_bundle_and_precision(
                    model,
                    cache,
                    self.profile.isa_tier,
                    &self.shared,
                    &fresh_bundle,
                    self.vocoder_precision,
                )
            },
        )?;
        let mut parked_during_activate = false;
        let discarded = {
            let _guard = self.residency_lock.lock().unwrap_or_else(|e| e.into_inner());
            let mut slot = self.prepared.write().unwrap_or_else(|e| e.into_inner());
            if self.residency_epoch.load(Ordering::Acquire) != epoch {
                parked_during_activate = true;
                Some(fresh)
            } else if slot.is_some() {
                self.residency
                    .store(ResidencyState::Active as u8, Ordering::Release);
                Some(fresh)
            } else {
                *slot = Some(Arc::new(fresh));
                self.residency
                    .store(ResidencyState::Active as u8, Ordering::Release);
                None
            }
        };
        // Drop any losing `PreparedVox` strictly outside `residency_lock` and the `prepared` lock.
        drop(discarded);
        if parked_during_activate {
            return Err(TtsError::Internal(
                "engine parked concurrently during activate_npu".into(),
            ));
        }
        Ok(())
    }

    fn is_healthy(&self) -> bool {
        let guard = self.prepared.read().unwrap_or_else(|e| e.into_inner());
        match guard.as_ref() {
            None => true, // Parked cleanly
            Some(resident) => !resident.borrow_owner().2.is_poisoned(),
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn into_any_arc(self: Arc<Self>) -> Arc<dyn Any + Send + Sync> {
        self
    }
}

/// [`ModelFactory`] loading `voxcpm15` / `voxcpm2` `.qtts` containers into [`VoxCpm15Pipeline`].
#[derive(Debug, Default, Clone, Copy)]
pub struct VoxCpmModelFactory {
    pub native_output: bool,
}

impl VoxCpmModelFactory {
    pub const fn contract() -> Self {
        Self {
            native_output: false,
        }
    }

    pub const fn native() -> Self {
        Self {
            native_output: true,
        }
    }
}

impl voice_models::factory::TtsFactory for VoxCpmModelFactory {
    type Pipeline = VoxCpm15Pipeline;
}

impl ModelFactory for VoxCpmModelFactory {
    fn supports_arch(&self, arch: &str) -> bool {
        matches!(ModelArch::from_arch_str(arch), ModelArch::VoxCpm15)
    }

    fn npu_policy(&self) -> NpuPolicy {
        NpuPolicy::ExclusiveNpu
    }

    fn load(&self, req: &ModelLoadRequest<'_>) -> Result<Arc<dyn LoadedModel>, TtsError> {
        let container = match req.package.as_ref() {
            Some(pkg) => Arc::clone(pkg),
            None => Arc::new(QttsContainer::open(req.source)?),
        };
        let vox = VoxCpm15Pipeline::from_container_with_config(
            container,
            req.cache_dir,
            req.device.clone(),
            &req.config,
        )?
        .with_thermal_status(Arc::clone(&req.thermal));
        let vox = if self.native_output {
            vox.with_native_output()
        } else {
            vox
        };
        Ok(Arc::new(vox))
    }
}

#[cfg(test)]
mod language_tests {
    use std::collections::BTreeSet;

    use super::{VOXCPM15_SUPPORTED_LANGUAGES, VOXCPM2_SUPPORTED_LANGUAGES};

    #[test]
    fn voxcpm_supported_languages_are_all_registered() {
        assert_eq!(VOXCPM2_SUPPORTED_LANGUAGES.len(), 30);
        assert!(VOXCPM2_SUPPORTED_LANGUAGES.contains(&"th"));
        assert!(VOXCPM2_SUPPORTED_LANGUAGES.contains(&"es"));
        let mut seen = BTreeSet::new();
        for &code in VOXCPM2_SUPPORTED_LANGUAGES {
            assert!(seen.insert(code), "duplicate VoxCPM2 language `{code}`");
            assert!(
                voice_models::language_registry::is_registered_language(code),
                "VoxCPM2 declares unregistered language `{code}`"
            );
        }
        assert_eq!(VOXCPM15_SUPPORTED_LANGUAGES, &["zh", "en"]);
        let mut seen_15 = BTreeSet::new();
        for &code in VOXCPM15_SUPPORTED_LANGUAGES {
            assert!(seen_15.insert(code), "duplicate VoxCPM 1.5 language `{code}`");
            assert!(
                voice_models::language_registry::is_registered_language(code),
                "VoxCPM 1.5 declares unregistered language `{code}`"
            );
        }
    }
}
