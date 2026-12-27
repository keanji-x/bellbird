//! CoreML ANE [`AccelBackend`] implementation for Ming 3.0 TTS 0.5B (`ming_dense`).
//!
//! 100% safe Rust (0 `unsafe`). All 20 canonical subgraphs execute on
//! `CoreMlComputeUnits::CpuAndNeuralEngine` with lazy per-subgraph initialization,
//! short-lock FP16 scratch reuse, and strict shape/name/finiteness validation.

use std::ffi::CStr;
use std::path::Path;
use std::sync::{Arc, Mutex};

use voice_contract::TtsError;
use voice_hal::plugin_abi::{
    AccelInfo, AccelRunParams, TensorIn, TensorOut, VOICE_ACCEL_ABI_VERSION,
};
use voice_runtime::{AccelBackend, AccelBackendHealth, AccelTarget, CompiledSubgraph, PerfHint};

use crate::common::{is_real_non_symlink_dir, LazyCoreMlFn};
use crate::ffi::{CoreMlInput, CoreMlOutput};
use crate::layout::{
    check_f16_slice_finite, checked_f16_to_f32, checked_f32_to_f16, pack_2d_f32_to_4d_f16,
    unpack_4d_f16_to_2d_f32,
};
use crate::ming::bundle::ValidatedMingCoreMlBundle;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TensorLayout {
    /// Zero-transpose flat copy between host FP32 and ANE 4D FP16.
    Flat,
    /// Row-major host `[N, C]` <-> ANE 4D `[1, C, 1, N]` transpose.
    Transpose2d { n: usize, c: usize },
}

#[derive(Debug, Clone, Copy)]
struct TensorSpec {
    name: &'static CStr,
    host_rank: u32,
    host_dims: [u32; 4],
    ane_dims: [u32; 4],
    layout: TensorLayout,
}

impl TensorSpec {
    const fn host_len(&self) -> usize {
        let mut prod = 1usize;
        let mut i = 0usize;
        while i < self.host_rank as usize {
            prod *= self.host_dims[i] as usize;
            i += 1;
        }
        prod
    }

    const fn ane_len(&self) -> usize {
        (self.ane_dims[0] as usize)
            * (self.ane_dims[1] as usize)
            * (self.ane_dims[2] as usize)
            * (self.ane_dims[3] as usize)
    }
}

#[derive(Debug, Clone, Copy)]
struct MingSubgraphSpec {
    role: &'static str,
    inputs: &'static [TensorSpec],
    outputs: &'static [TensorSpec],
}

const DEC_INPUTS: &[TensorSpec] = &[
    TensorSpec {
        name: c"x",
        host_rank: 2,
        host_dims: [1, 896, 0, 0],
        ane_dims: [1, 896, 1, 1],
        layout: TensorLayout::Flat,
    },
    TensorSpec {
        name: c"past",
        host_rank: 4,
        host_dims: [1, 16, 383, 64],
        ane_dims: [1, 16, 383, 64],
        layout: TensorLayout::Flat,
    },
    TensorSpec {
        name: c"cos",
        host_rank: 2,
        host_dims: [1, 64, 0, 0],
        ane_dims: [1, 1, 1, 64],
        layout: TensorLayout::Flat,
    },
    TensorSpec {
        name: c"sin",
        host_rank: 2,
        host_dims: [1, 64, 0, 0],
        ane_dims: [1, 1, 1, 64],
        layout: TensorLayout::Flat,
    },
    TensorSpec {
        name: c"mask",
        host_rank: 4,
        host_dims: [1, 1, 1, 384],
        ane_dims: [1, 1, 1, 384],
        layout: TensorLayout::Flat,
    },
];

const DEC_OUTPUTS: &[TensorSpec] = &[
    TensorSpec {
        name: c"hidden",
        host_rank: 2,
        host_dims: [1, 896, 0, 0],
        ane_dims: [1, 896, 1, 1],
        layout: TensorLayout::Flat,
    },
    TensorSpec {
        name: c"kv",
        host_rank: 4,
        host_dims: [1, 16, 1, 64],
        ane_dims: [1, 16, 1, 64],
        layout: TensorLayout::Flat,
    },
];

const PREFILL_INPUTS: &[TensorSpec] = &[
    TensorSpec {
        name: c"input",
        host_rank: 2,
        host_dims: [128, 896, 0, 0],
        ane_dims: [1, 896, 1, 128],
        layout: TensorLayout::Transpose2d { n: 128, c: 896 },
    },
    TensorSpec {
        name: c"past",
        host_rank: 4,
        host_dims: [1, 16, 40, 64],
        ane_dims: [1, 16, 40, 64],
        layout: TensorLayout::Flat,
    },
];

const PREFILL_OUTPUTS: &[TensorSpec] = &[
    TensorSpec {
        name: c"hidden",
        host_rank: 2,
        host_dims: [128, 896, 0, 0],
        ane_dims: [1, 896, 1, 128],
        layout: TensorLayout::Transpose2d { n: 128, c: 896 },
    },
    TensorSpec {
        name: c"kv",
        host_rank: 4,
        host_dims: [1, 16, 128, 64],
        ane_dims: [1, 16, 128, 64],
        layout: TensorLayout::Flat,
    },
];

const DIT_INPUTS: &[TensorSpec] = &[
    TensorSpec {
        name: c"latent",
        host_rank: 3,
        host_dims: [1, 1, 64, 0],
        ane_dims: [1, 64, 1, 1],
        layout: TensorLayout::Flat,
    },
    TensorSpec {
        name: c"time",
        host_rank: 1,
        host_dims: [1, 0, 0, 0],
        ane_dims: [1, 1, 1, 1],
        layout: TensorLayout::Flat,
    },
    TensorSpec {
        name: c"condition",
        host_rank: 3,
        host_dims: [1, 1, 896, 0],
        ane_dims: [1, 896, 1, 1],
        layout: TensorLayout::Flat,
    },
    TensorSpec {
        name: c"previous",
        host_rank: 3,
        host_dims: [1, 1, 64, 0],
        ane_dims: [1, 64, 1, 1],
        layout: TensorLayout::Flat,
    },
    TensorSpec {
        name: c"guidance",
        host_rank: 1,
        host_dims: [1, 0, 0, 0],
        ane_dims: [1, 1, 1, 1],
        layout: TensorLayout::Flat,
    },
];

const DIT_OUTPUTS: &[TensorSpec] = &[TensorSpec {
    name: c"velocity",
    host_rank: 3,
    host_dims: [1, 1, 64, 0],
    ane_dims: [1, 64, 1, 1],
    layout: TensorLayout::Flat,
}];

const FEEDBACK_INPUTS: &[TensorSpec] = &[TensorSpec {
    name: c"latent",
    host_rank: 3,
    host_dims: [1, 1, 64, 0],
    ane_dims: [1, 64, 1, 1],
    layout: TensorLayout::Flat,
}];

const FEEDBACK_OUTPUTS: &[TensorSpec] = &[TensorSpec {
    name: c"embedding",
    host_rank: 3,
    host_dims: [1, 1, 896, 0],
    ane_dims: [1, 896, 1, 1],
    layout: TensorLayout::Flat,
}];

const WAVE_INPUTS: &[TensorSpec] = &[TensorSpec {
    name: c"input",
    host_rank: 2,
    host_dims: [160, 896, 0, 0],
    ane_dims: [1, 896, 1, 160],
    layout: TensorLayout::Transpose2d { n: 160, c: 896 },
}];

const WAVE_MID_OUTPUTS: &[TensorSpec] = &[TensorSpec {
    name: c"output",
    host_rank: 2,
    host_dims: [160, 896, 0, 0],
    ane_dims: [1, 896, 1, 160],
    layout: TensorLayout::Transpose2d { n: 160, c: 896 },
}];

const WAVE_LAST_OUTPUTS: &[TensorSpec] = &[TensorSpec {
    name: c"output",
    host_rank: 2,
    host_dims: [160, 3530, 0, 0],
    ane_dims: [1, 3530, 1, 160],
    layout: TensorLayout::Transpose2d { n: 160, c: 3530 },
}];

const SPEC_DEC: MingSubgraphSpec = MingSubgraphSpec {
    role: "pri",
    inputs: DEC_INPUTS,
    outputs: DEC_OUTPUTS,
};
const SPEC_PREFILL: MingSubgraphSpec = MingSubgraphSpec {
    role: "pri",
    inputs: PREFILL_INPUTS,
    outputs: PREFILL_OUTPUTS,
};
const SPEC_DIT: MingSubgraphSpec = MingSubgraphSpec {
    role: "pri",
    inputs: DIT_INPUTS,
    outputs: DIT_OUTPUTS,
};
const SPEC_FEEDBACK: MingSubgraphSpec = MingSubgraphSpec {
    role: "pri",
    inputs: FEEDBACK_INPUTS,
    outputs: FEEDBACK_OUTPUTS,
};
const SPEC_WAVE_MID: MingSubgraphSpec = MingSubgraphSpec {
    role: "voc",
    inputs: WAVE_INPUTS,
    outputs: WAVE_MID_OUTPUTS,
};
const SPEC_WAVE_LAST: MingSubgraphSpec = MingSubgraphSpec {
    role: "voc",
    inputs: WAVE_INPUTS,
    outputs: WAVE_LAST_OUTPUTS,
};

fn subgraph_spec(subgraph_id: &str) -> Option<MingSubgraphSpec> {
    match subgraph_id {
        "ming.dec0" | "ming.dec1" | "ming.dec2" | "ming.dec3" | "ming.dec4" | "ming.dec5" => {
            Some(SPEC_DEC)
        }
        "ming.prefill0" | "ming.prefill1" | "ming.prefill2" | "ming.prefill3" | "ming.prefill4"
        | "ming.prefill5" => Some(SPEC_PREFILL),
        "ming.dit" => Some(SPEC_DIT),
        "ming.feedback" => Some(SPEC_FEEDBACK),
        "ming.wave0" | "ming.wave1" | "ming.wave2" | "ming.wave3" | "ming.wave4" => {
            Some(SPEC_WAVE_MID)
        }
        "ming.wave5" => Some(SPEC_WAVE_LAST),
        _ => None,
    }
}

fn resolve_tensor_indices<'a>(
    subgraph_id: &str,
    kind: &str,
    actual: impl ExactSizeIterator<Item = (&'a CStr, u32, [u32; 4], usize)>,
    specs: &[TensorSpec],
) -> Result<Vec<usize>, String> {
    if actual.len() != specs.len() {
        return Err(format!(
            "{subgraph_id}: expected {} {kind} tensor(s), got {}",
            specs.len(),
            actual.len()
        ));
    }
    let mut map: Vec<Option<usize>> = vec![None; specs.len()];
    for (idx, (name, rank, dims, data_len)) in actual.enumerate() {
        let Some(spec_idx) = specs.iter().position(|s| s.name == name) else {
            return Err(format!(
                "{subgraph_id}: unexpected {kind} tensor `{}`",
                name.to_string_lossy()
            ));
        };
        if map[spec_idx].is_some() {
            return Err(format!(
                "{subgraph_id}: duplicate {kind} tensor `{}`",
                name.to_string_lossy()
            ));
        }
        let spec = &specs[spec_idx];
        if rank != spec.host_rank {
            return Err(format!(
                "{subgraph_id}: {kind} `{}` expected rank {}, got {rank}",
                name.to_string_lossy(),
                spec.host_rank
            ));
        }
        for i in 0..spec.host_rank as usize {
            if dims[i] != spec.host_dims[i] {
                return Err(format!(
                    "{subgraph_id}: {kind} `{}` dim[{i}] expected {}, got {}",
                    name.to_string_lossy(),
                    spec.host_dims[i],
                    dims[i]
                ));
            }
        }
        let expected_len = spec.host_len();
        if data_len != expected_len {
            return Err(format!(
                "{subgraph_id}: {kind} `{}` expected len {expected_len}, got {data_len}",
                name.to_string_lossy()
            ));
        }
        map[spec_idx] = Some(idx);
    }
    map.into_iter()
        .enumerate()
        .map(|(i, slot)| {
            slot.ok_or_else(|| {
                format!(
                    "{subgraph_id}: missing {kind} tensor `{}`",
                    specs[i].name.to_string_lossy()
                )
            })
        })
        .collect()
}

struct MingScratch {
    inputs: Vec<Vec<u16>>,
    outputs: Vec<Vec<u16>>,
}

const FP16_MAX_FINITE: f32 = 65_504.0;

fn check_f32_slice_f16_representable(label: &str, slice: &[f32]) -> Result<(), String> {
    if let Some((idx, &val)) = slice
        .iter()
        .enumerate()
        .find(|(_, &v)| !v.is_finite() || v.abs() > FP16_MAX_FINITE)
    {
        return Err(format!(
            "{label}: non-finite or FP16-overflow FP32 value {val} at index {idx}"
        ));
    }
    Ok(())
}

impl MingScratch {
    fn for_spec(spec: MingSubgraphSpec) -> Self {
        Self {
            inputs: spec.inputs.iter().map(|s| vec![0u16; s.ane_len()]).collect(),
            outputs: spec
                .outputs
                .iter()
                .map(|s| vec![0u16; s.ane_len()])
                .collect(),
        }
    }

    fn pack_inputs(
        &mut self,
        subgraph_id: &str,
        specs: &[TensorSpec],
        inputs: &[TensorIn<'_>],
        in_order: &[usize],
    ) -> Result<(), String> {
        for (slot, (&spec, &src_idx)) in specs.iter().zip(in_order.iter()).enumerate() {
            let label = format!("{subgraph_id}.{}", spec.name.to_string_lossy());
            let src = inputs[src_idx].data;
            // Reject NaN, ±Inf, and FP32 values beyond FP16 max before `voice-hal` saturates
            // finite overflow to ±65504.0, then double-check converted FP16 bits.
            check_f32_slice_f16_representable(&label, src)?;
            let dst = &mut self.inputs[slot];
            match spec.layout {
                TensorLayout::Flat => checked_f32_to_f16(src, dst)?,
                TensorLayout::Transpose2d { n, c } => pack_2d_f32_to_4d_f16(src, n, c, dst)?,
            }
            check_f16_slice_finite(&label, dst).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn unpack_outputs(
        &self,
        subgraph_id: &str,
        specs: &[TensorSpec],
        outputs: &mut [TensorOut<'_>],
        out_order: &[usize],
    ) -> Result<(), String> {
        // Two-pass transactional writeback: validate finiteness across all outputs before
        // mutating any caller buffer.
        for (slot, spec) in specs.iter().enumerate() {
            let src = &self.outputs[slot];
            let label = format!("{subgraph_id}.{}", spec.name.to_string_lossy());
            check_f16_slice_finite(&label, src).map_err(|e| e.to_string())?;
        }
        for (slot, (&spec, &dst_idx)) in specs.iter().zip(out_order.iter()).enumerate() {
            let src = &self.outputs[slot];
            let dst = &mut *outputs[dst_idx].data;
            match spec.layout {
                TensorLayout::Flat => checked_f16_to_f32(src, dst)?,
                TensorLayout::Transpose2d { n, c } => unpack_4d_f16_to_2d_f32(src, n, c, dst)?,
            }
        }
        Ok(())
    }

    fn build_and_run(
        &mut self,
        spec: MingSubgraphSpec,
        exec: impl FnOnce(&[CoreMlInput<'_>], &mut [CoreMlOutput<'_>]) -> Result<(), String>,
    ) -> Result<(), String> {
        let mut c_ins = Vec::with_capacity(spec.inputs.len());
        for (ts, buf) in spec.inputs.iter().zip(self.inputs.iter()) {
            c_ins.push(CoreMlInput::f16(ts.name, &ts.ane_dims, buf)?);
        }
        let mut c_outs = Vec::with_capacity(spec.outputs.len());
        for (ts, buf) in spec.outputs.iter().zip(self.outputs.iter_mut()) {
            c_outs.push(CoreMlOutput::f16(ts.name, &ts.ane_dims, buf)?);
        }
        exec(&c_ins, &mut c_outs)
    }
}

/// CoreML ANE [`AccelBackend`] for validated Ming 3.0 TTS bundles.
pub struct CoreMlMingBackend {
    validated: ValidatedMingCoreMlBundle,
    target: AccelTarget,
    health: Arc<AccelBackendHealth>,
}

impl CoreMlMingBackend {
    pub fn new(validated: ValidatedMingCoreMlBundle) -> Self {
        Self {
            validated,
            target: AccelTarget::from_tag("coreml:ane").expect("valid coreml:ane tag"),
            health: Arc::new(AccelBackendHealth::new()),
        }
    }

    pub fn target_tag(&self) -> &str {
        self.target.as_str()
    }

    pub const fn max_batch(&self) -> usize {
        1
    }

    pub fn validated_bundle(&self) -> &ValidatedMingCoreMlBundle {
        &self.validated
    }
}

impl AccelBackend for CoreMlMingBackend {
    fn backend_id(&self) -> &str {
        "coreml"
    }

    fn target(&self) -> AccelTarget {
        self.target
    }

    fn health(&self) -> &Arc<AccelBackendHealth> {
        &self.health
    }

    fn open_subgraph(
        &self,
        subgraph_id: &str,
        model_dir: &Path,
        model_fingerprint: [u8; 16],
        _initial_perf_hint: PerfHint,
    ) -> Result<Arc<dyn CompiledSubgraph>, TtsError> {
        if model_fingerprint != self.validated.model_fp {
            return Err(TtsError::InvalidModel(format!(
                "Ming CoreML subgraph `{subgraph_id}` model_fingerprint mismatch"
            )));
        }
        if !is_real_non_symlink_dir(model_dir)? {
            return Err(TtsError::InvalidModel(format!(
                "Ming CoreML graph_dir must be a real directory: {}",
                model_dir.display()
            )));
        }
        let expected_dir = std::fs::canonicalize(&self.validated.bundle_dir).map_err(|e| {
            TtsError::InvalidModel(format!("canonicalize validated Ming bundle_dir: {e}"))
        })?;
        let actual_dir = std::fs::canonicalize(model_dir).map_err(|e| {
            TtsError::InvalidModel(format!(
                "canonicalize Ming graph_dir {}: {e}",
                model_dir.display()
            ))
        })?;
        if actual_dir != expected_dir {
            return Err(TtsError::InvalidModel(format!(
                "Ming CoreML backend bound to {}, cannot serve {}",
                expected_dir.display(),
                actual_dir.display()
            )));
        }

        let spec = subgraph_spec(subgraph_id).ok_or_else(|| {
            TtsError::InvalidModel(format!("unsupported CoreML Ming subgraph `{subgraph_id}`"))
        })?;
        let resolved = self.validated.subgraph(subgraph_id).ok_or_else(|| {
            TtsError::InvalidModel(format!(
                "validated Ming CoreML bundle missing subgraph `{subgraph_id}`"
            ))
        })?;

        let perf_tag = subgraph_id.replace('.', "_");
        let lazy_fn = LazyCoreMlFn::new_tagged(
            resolved.mlmodelc_path.clone(),
            resolved.fn_name,
            &perf_tag,
            spec.role,
        );
        let info = AccelInfo {
            abi_version: VOICE_ACCEL_ABI_VERSION,
            max_batch: 1,
            flags: 0,
            backend_id: "coreml".to_string(),
            target_tag: "coreml:ane".to_string(),
            backend_name: "AppleANE".to_string(),
        };

        Ok(Arc::new(CoreMlMingSubgraph {
            subgraph_id: subgraph_id.to_string(),
            info,
            health: Arc::clone(&self.health),
            spec,
            lazy_fn,
            scratch: Mutex::new(MingScratch::for_spec(spec)),
        }))
    }
}

/// Lazily initialized CoreML ANE subgraph handle for one canonical Ming subgraph.
pub struct CoreMlMingSubgraph {
    subgraph_id: String,
    info: AccelInfo,
    health: Arc<AccelBackendHealth>,
    spec: MingSubgraphSpec,
    lazy_fn: LazyCoreMlFn,
    scratch: Mutex<MingScratch>,
}

impl CoreMlMingSubgraph {
    fn validate_io(
        &self,
        inputs: &[TensorIn<'_>],
        outputs: &mut [TensorOut<'_>],
        params: &AccelRunParams,
    ) -> Result<(Vec<usize>, Vec<usize>), String> {
        if params.batch_size != 1 {
            return Err(format!(
                "{}: expected batch_size=1, got {}",
                self.subgraph_id, params.batch_size
            ));
        }
        let in_order = resolve_tensor_indices(
            &self.subgraph_id,
            "input",
            inputs
                .iter()
                .map(|t| (t.name, t.rank, t.dims, t.data.len())),
            self.spec.inputs,
        )?;
        let out_order = resolve_tensor_indices(
            &self.subgraph_id,
            "output",
            outputs
                .iter()
                .map(|t| (t.name, t.rank, t.dims, t.data.len())),
            self.spec.outputs,
        )?;
        Ok((in_order, out_order))
    }
}

impl CompiledSubgraph for CoreMlMingSubgraph {
    fn subgraph_id(&self) -> &str {
        &self.subgraph_id
    }

    fn backend_name(&self) -> &str {
        &self.info.backend_name
    }

    fn info(&self) -> &AccelInfo {
        &self.info
    }

    fn health(&self) -> &Arc<AccelBackendHealth> {
        &self.health
    }

    fn run_raw(
        &self,
        inputs: &[TensorIn<'_>],
        outputs: &mut [TensorOut<'_>],
        params: &AccelRunParams,
    ) -> Result<(), String> {
        let (in_order, out_order) = self.validate_io(inputs, outputs, params)?;
        // Acquire/open the CoreML model strictly OUTSIDE the scratch mutex.
        let model = self.lazy_fn.get()?;
        let res = {
            let mut scratch = self
                .scratch
                .lock()
                .map_err(|_| format!("{}: scratch lock poisoned", self.subgraph_id))?;
            scratch.pack_inputs(&self.subgraph_id, self.spec.inputs, inputs, &in_order)?;
            scratch.build_and_run(self.spec, |c_ins, c_outs| {
                model.predict_no_flush(c_ins, c_outs).map(|_| ())
            })?;
            scratch.unpack_outputs(&self.subgraph_id, self.spec.outputs, outputs, &out_order)
        };
        // Emit telemetry strictly OUTSIDE the scratch mutex.
        model.flush_perf_if_due();
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ming::bundle::{validate_ming_coreml_bundle, MING_REQUIRED_SUBGRAPHS};
    use voice_hal::quant::f16_to_f32;
    use voice_runtime::diagnostics;

    struct TempDir(std::path::PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "voice_apple_coreml_ming_backend_{tag}_{}_{id}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn make_backend(dir: &Path, fp: [u8; 16]) -> CoreMlMingBackend {
        let fp_hex: String = fp.iter().map(|b| format!("{b:02x}")).collect();
        let make_mlc = |name: &str| {
            let p = dir.join(name);
            let w = p.join("weights");
            std::fs::create_dir_all(&w).unwrap();
            std::fs::write(p.join("metadata.json"), br#"{"ok":true}"#).unwrap();
            std::fs::write(w.join("weight.bin"), b"abcd").unwrap();
        };
        make_mlc("ming.dit.mlmodelc");
        make_mlc("ming.feedback.mlmodelc");
        for i in 0..6 {
            make_mlc(&format!("ming.lm{i}.mlmodelc"));
            make_mlc(&format!("ming.wave{i}.mlmodelc"));
        }
        let subs_json = serde_json::to_string(&MING_REQUIRED_SUBGRAPHS).unwrap();
        std::fs::write(
            dir.join("accel_bundle_manifest.json"),
            format!(
                r#"{{"schema_version":1,"backend_id":"coreml","target_tag":"coreml:ane","model_fp":"{fp_hex}","subgraphs":{subs_json}}}"#
            ),
        )
        .unwrap();
        let validated = validate_ming_coreml_bundle(dir, Some(fp)).unwrap();
        CoreMlMingBackend::new(validated)
    }

    #[test]
    fn open_subgraph_binds_fingerprint_dir_and_known_ids() {
        let fp = [0x55; 16];
        let td = TempDir::new("bind");
        let other = TempDir::new("other");
        let backend = make_backend(&td.0, fp);

        assert_eq!(backend.backend_id(), "coreml");
        assert_eq!(backend.target_tag(), "coreml:ane");
        assert_eq!(backend.max_batch(), 1);

        // Wrong fingerprint rejected.
        assert!(backend
            .open_subgraph("ming.dit", &td.0, [0x66; 16], PerfHint::Balanced)
            .is_err());

        // Different directory rejected.
        assert!(backend
            .open_subgraph("ming.dit", &other.0, fp, PerfHint::Balanced)
            .is_err());

        // Unknown subgraph rejected.
        assert!(backend
            .open_subgraph("ming.unknown", &td.0, fp, PerfHint::Balanced)
            .is_err());

        // All 20 canonical subgraphs open lazily without requiring CoreML hardware.
        for id in MING_REQUIRED_SUBGRAPHS {
            let sg = backend
                .open_subgraph(id, &td.0, fp, PerfHint::Balanced)
                .unwrap_or_else(|e| panic!("open {id} failed: {e}"));
            assert_eq!(sg.subgraph_id(), id);
            assert_eq!(sg.backend_name(), "AppleANE");
            assert_eq!(sg.info().backend_id, "coreml");
            assert_eq!(sg.info().target_tag, "coreml:ane");
            assert_eq!(sg.info().max_batch, 1);
            // Telemetry tag must pass Zero-PII ident sanitization verbatim (no dots).
            let tag = id.replace('.', "_");
            assert_eq!(crate::perf::sanitize_coreml_ident(&tag), tag);
        }
        let _ = diagnostics::enabled();
    }

    #[derive(Clone, Copy)]
    struct ExpectedTensor {
        name: &'static CStr,
        rank: u32,
        dims: [u32; 4],
        len: usize,
        transposed_2d: Option<(usize, usize)>,
    }

    struct ExpectedSubgraph {
        id: &'static str,
        inputs: &'static [ExpectedTensor],
        outputs: &'static [ExpectedTensor],
    }

    const EXP_DEC_IN: &[ExpectedTensor] = &[
        ExpectedTensor { name: c"x", rank: 2, dims: [1, 896, 0, 0], len: 896, transposed_2d: None },
        ExpectedTensor { name: c"past", rank: 4, dims: [1, 16, 383, 64], len: 16 * 383 * 64, transposed_2d: None },
        ExpectedTensor { name: c"cos", rank: 2, dims: [1, 64, 0, 0], len: 64, transposed_2d: None },
        ExpectedTensor { name: c"sin", rank: 2, dims: [1, 64, 0, 0], len: 64, transposed_2d: None },
        ExpectedTensor { name: c"mask", rank: 4, dims: [1, 1, 1, 384], len: 384, transposed_2d: None },
    ];
    const EXP_DEC_OUT: &[ExpectedTensor] = &[
        ExpectedTensor { name: c"hidden", rank: 2, dims: [1, 896, 0, 0], len: 896, transposed_2d: None },
        ExpectedTensor { name: c"kv", rank: 4, dims: [1, 16, 1, 64], len: 16 * 64, transposed_2d: None },
    ];
    const EXP_PF_IN: &[ExpectedTensor] = &[
        ExpectedTensor { name: c"input", rank: 2, dims: [128, 896, 0, 0], len: 128 * 896, transposed_2d: Some((128, 896)) },
        ExpectedTensor { name: c"past", rank: 4, dims: [1, 16, 40, 64], len: 16 * 40 * 64, transposed_2d: None },
    ];
    const EXP_PF_OUT: &[ExpectedTensor] = &[
        ExpectedTensor { name: c"hidden", rank: 2, dims: [128, 896, 0, 0], len: 128 * 896, transposed_2d: Some((128, 896)) },
        ExpectedTensor { name: c"kv", rank: 4, dims: [1, 16, 128, 64], len: 16 * 128 * 64, transposed_2d: None },
    ];
    const EXP_DIT_IN: &[ExpectedTensor] = &[
        ExpectedTensor { name: c"latent", rank: 3, dims: [1, 1, 64, 0], len: 64, transposed_2d: None },
        ExpectedTensor { name: c"time", rank: 1, dims: [1, 0, 0, 0], len: 1, transposed_2d: None },
        ExpectedTensor { name: c"condition", rank: 3, dims: [1, 1, 896, 0], len: 896, transposed_2d: None },
        ExpectedTensor { name: c"previous", rank: 3, dims: [1, 1, 64, 0], len: 64, transposed_2d: None },
        ExpectedTensor { name: c"guidance", rank: 1, dims: [1, 0, 0, 0], len: 1, transposed_2d: None },
    ];
    const EXP_DIT_OUT: &[ExpectedTensor] = &[
        ExpectedTensor { name: c"velocity", rank: 3, dims: [1, 1, 64, 0], len: 64, transposed_2d: None },
    ];
    const EXP_FB_IN: &[ExpectedTensor] = &[
        ExpectedTensor { name: c"latent", rank: 3, dims: [1, 1, 64, 0], len: 64, transposed_2d: None },
    ];
    const EXP_FB_OUT: &[ExpectedTensor] = &[
        ExpectedTensor { name: c"embedding", rank: 3, dims: [1, 1, 896, 0], len: 896, transposed_2d: None },
    ];
    const EXP_WAVE_IN: &[ExpectedTensor] = &[
        ExpectedTensor { name: c"input", rank: 2, dims: [160, 896, 0, 0], len: 160 * 896, transposed_2d: Some((160, 896)) },
    ];
    const EXP_WAVE_MID_OUT: &[ExpectedTensor] = &[
        ExpectedTensor { name: c"output", rank: 2, dims: [160, 896, 0, 0], len: 160 * 896, transposed_2d: Some((160, 896)) },
    ];
    const EXP_WAVE_LAST_OUT: &[ExpectedTensor] = &[
        ExpectedTensor { name: c"output", rank: 2, dims: [160, 3530, 0, 0], len: 160 * 3530, transposed_2d: Some((160, 3530)) },
    ];

    const EXPECTED_CONTRACTS: &[ExpectedSubgraph] = &[
        ExpectedSubgraph { id: "ming.dit", inputs: EXP_DIT_IN, outputs: EXP_DIT_OUT },
        ExpectedSubgraph { id: "ming.feedback", inputs: EXP_FB_IN, outputs: EXP_FB_OUT },
        ExpectedSubgraph { id: "ming.dec0", inputs: EXP_DEC_IN, outputs: EXP_DEC_OUT },
        ExpectedSubgraph { id: "ming.dec1", inputs: EXP_DEC_IN, outputs: EXP_DEC_OUT },
        ExpectedSubgraph { id: "ming.dec2", inputs: EXP_DEC_IN, outputs: EXP_DEC_OUT },
        ExpectedSubgraph { id: "ming.dec3", inputs: EXP_DEC_IN, outputs: EXP_DEC_OUT },
        ExpectedSubgraph { id: "ming.dec4", inputs: EXP_DEC_IN, outputs: EXP_DEC_OUT },
        ExpectedSubgraph { id: "ming.dec5", inputs: EXP_DEC_IN, outputs: EXP_DEC_OUT },
        ExpectedSubgraph { id: "ming.prefill0", inputs: EXP_PF_IN, outputs: EXP_PF_OUT },
        ExpectedSubgraph { id: "ming.prefill1", inputs: EXP_PF_IN, outputs: EXP_PF_OUT },
        ExpectedSubgraph { id: "ming.prefill2", inputs: EXP_PF_IN, outputs: EXP_PF_OUT },
        ExpectedSubgraph { id: "ming.prefill3", inputs: EXP_PF_IN, outputs: EXP_PF_OUT },
        ExpectedSubgraph { id: "ming.prefill4", inputs: EXP_PF_IN, outputs: EXP_PF_OUT },
        ExpectedSubgraph { id: "ming.prefill5", inputs: EXP_PF_IN, outputs: EXP_PF_OUT },
        ExpectedSubgraph { id: "ming.wave0", inputs: EXP_WAVE_IN, outputs: EXP_WAVE_MID_OUT },
        ExpectedSubgraph { id: "ming.wave1", inputs: EXP_WAVE_IN, outputs: EXP_WAVE_MID_OUT },
        ExpectedSubgraph { id: "ming.wave2", inputs: EXP_WAVE_IN, outputs: EXP_WAVE_MID_OUT },
        ExpectedSubgraph { id: "ming.wave3", inputs: EXP_WAVE_IN, outputs: EXP_WAVE_MID_OUT },
        ExpectedSubgraph { id: "ming.wave4", inputs: EXP_WAVE_IN, outputs: EXP_WAVE_MID_OUT },
        ExpectedSubgraph { id: "ming.wave5", inputs: EXP_WAVE_IN, outputs: EXP_WAVE_LAST_OUT },
    ];

    #[test]
    fn all_20_subgraph_specs_match_literal_contracts_and_roundtrip_layouts() {
        assert_eq!(EXPECTED_CONTRACTS.len(), MING_REQUIRED_SUBGRAPHS.len());
        for expected in EXPECTED_CONTRACTS {
            let id = expected.id;
            assert!(MING_REQUIRED_SUBGRAPHS.contains(&id));
            let spec = subgraph_spec(id).expect("spec exists");
            let mut scratch = MingScratch::for_spec(spec);

            // Build host input descriptors strictly from the independent literal expectation table.
            let in_vecs: Vec<Vec<f32>> = expected
                .inputs
                .iter()
                .enumerate()
                .map(|(k, ts)| {
                    (0..ts.len)
                        .map(|i| (((i + k * 13) % 31) as f32 - 15.0) * 0.125)
                        .collect()
                })
                .collect();
            let in_tensors: Vec<TensorIn<'_>> = expected
                .inputs
                .iter()
                .zip(in_vecs.iter())
                .map(|(ts, buf)| TensorIn::new(ts.name, buf, ts.rank, ts.dims))
                .collect();
            assert!(resolve_tensor_indices(
                id,
                "input",
                in_tensors
                    .iter()
                    .map(|t| (t.name, t.rank, t.dims, t.data.len())),
                spec.inputs,
            )
            .is_ok());

            // Reversed order must still resolve strictly by name.
            let rev_in: Vec<TensorIn<'_>> = expected
                .inputs
                .iter()
                .zip(in_vecs.iter())
                .rev()
                .map(|(ts, buf)| TensorIn::new(ts.name, buf, ts.rank, ts.dims))
                .collect();
            let rev_order = resolve_tensor_indices(
                id,
                "input",
                rev_in.iter().map(|t| (t.name, t.rank, t.dims, t.data.len())),
                spec.inputs,
            )
            .unwrap();
            scratch
                .pack_inputs(id, spec.inputs, &rev_in, &rev_order)
                .unwrap();

            for (slot, (ts, src)) in expected.inputs.iter().zip(in_vecs.iter()).enumerate() {
                match ts.transposed_2d {
                    None => {
                        for (i, &val) in src.iter().enumerate() {
                            assert_eq!(f16_to_f32(scratch.inputs[slot][i]), val, "{id} flat in");
                        }
                    }
                    Some((n, c)) => {
                        for &(r, ch) in
                            &[(0, 0), (0, c - 1), (n - 1, 0), (n - 1, c - 1), (n / 2, c / 3)]
                        {
                            assert_eq!(
                                f16_to_f32(scratch.inputs[slot][ch * n + r]),
                                src[r * c + ch],
                                "{id} transpose in ({r},{ch})"
                            );
                        }
                    }
                }
            }

            // Build host output descriptors strictly from the independent literal expectation table.
            let mut out_expected: Vec<Vec<f32>> = Vec::with_capacity(expected.outputs.len());
            for (slot, ts) in expected.outputs.iter().enumerate() {
                let host: Vec<f32> = (0..ts.len)
                    .map(|i| (((i + slot * 7) % 29) as f32 - 14.0) * 0.25)
                    .collect();
                match ts.transposed_2d {
                    None => {
                        checked_f32_to_f16(&host, &mut scratch.outputs[slot]).unwrap();
                    }
                    Some((n, c)) => {
                        pack_2d_f32_to_4d_f16(&host, n, c, &mut scratch.outputs[slot]).unwrap();
                    }
                }
                out_expected.push(host);
            }
            let mut out_vecs: Vec<Vec<f32>> =
                expected.outputs.iter().map(|ts| vec![0.0f32; ts.len]).collect();
            let mut out_tensors: Vec<TensorOut<'_>> = expected
                .outputs
                .iter()
                .zip(out_vecs.iter_mut())
                .map(|(ts, buf)| TensorOut::new(ts.name, buf, ts.rank, ts.dims))
                .collect();
            let out_order = resolve_tensor_indices(
                id,
                "output",
                out_tensors
                    .iter()
                    .map(|t| (t.name, t.rank, t.dims, t.data.len())),
                spec.outputs,
            )
            .unwrap();
            scratch
                .unpack_outputs(id, spec.outputs, &mut out_tensors, &out_order)
                .unwrap();
            for (got, exp) in out_tensors.iter().zip(out_expected.iter()) {
                assert_eq!(&*got.data, exp.as_slice(), "{id} output round-trip mismatch");
            }
        }
    }

    #[test]
    fn pack_inputs_rejects_nan_inf_and_f16_overflow_for_flat_and_transpose() {
        let bad_values = [
            ("nan", f32::NAN),
            ("pos_inf", f32::INFINITY),
            ("neg_inf", f32::NEG_INFINITY),
            ("fp16_overflow", 100_000.0_f32),
        ];

        // Flat layout: ming.dit `latent`
        for (kind, bad) in bad_values {
            let mut scratch = MingScratch::for_spec(SPEC_DIT);
            let mut latent = [0.0f32; 64];
            latent[17] = bad;
            let time = [0.0f32; 1];
            let cond = [0.0f32; 896];
            let prev = [0.0f32; 64];
            let guid = [1.0f32; 1];
            let ins = [
                TensorIn::new(c"latent", &latent, 3, [1, 1, 64, 0]),
                TensorIn::new(c"time", &time, 1, [1, 0, 0, 0]),
                TensorIn::new(c"condition", &cond, 3, [1, 1, 896, 0]),
                TensorIn::new(c"previous", &prev, 3, [1, 1, 64, 0]),
                TensorIn::new(c"guidance", &guid, 1, [1, 0, 0, 0]),
            ];
            let order = resolve_tensor_indices(
                "ming.dit",
                "input",
                ins.iter().map(|t| (t.name, t.rank, t.dims, t.data.len())),
                SPEC_DIT.inputs,
            )
            .unwrap();
            let err = scratch
                .pack_inputs("ming.dit", SPEC_DIT.inputs, &ins, &order)
                .expect_err("flat non-finite/overflow input must fail");
            assert!(
                err.contains("ming.dit.latent") && err.contains("non-finite"),
                "flat {kind}: unexpected err: {err}"
            );
        }

        // Transpose2d layout: ming.prefill0 `input`
        for (kind, bad) in bad_values {
            let mut scratch = MingScratch::for_spec(SPEC_PREFILL);
            let mut input = vec![0.0f32; 128 * 896];
            input[63 * 896 + 400] = bad;
            let past = vec![0.0f32; 16 * 40 * 64];
            let ins = [
                TensorIn::new(c"input", &input, 2, [128, 896, 0, 0]),
                TensorIn::new(c"past", &past, 4, [1, 16, 40, 64]),
            ];
            let order = resolve_tensor_indices(
                "ming.prefill0",
                "input",
                ins.iter().map(|t| (t.name, t.rank, t.dims, t.data.len())),
                SPEC_PREFILL.inputs,
            )
            .unwrap();
            let err = scratch
                .pack_inputs("ming.prefill0", SPEC_PREFILL.inputs, &ins, &order)
                .expect_err("transpose non-finite/overflow input must fail");
            assert!(
                err.contains("ming.prefill0.input") && err.contains("non-finite"),
                "transpose {kind}: unexpected err: {err}"
            );
        }
    }

    #[test]
    fn unpack_outputs_is_transactional_when_second_output_is_non_finite() {
        const SENTINEL_HIDDEN: f32 = -123.5;
        const SENTINEL_KV: f32 = 456.25;

        for (id, spec, hidden_len, hidden_rank, hidden_dims, kv_len, kv_dims) in [
            (
                "ming.dec0",
                SPEC_DEC,
                896usize,
                2u32,
                [1, 896, 0, 0],
                16 * 64usize,
                [1, 16, 1, 64],
            ),
            (
                "ming.prefill0",
                SPEC_PREFILL,
                128 * 896usize,
                2u32,
                [128, 896, 0, 0],
                16 * 128 * 64usize,
                [1, 16, 128, 64],
            ),
        ] {
            let mut scratch = MingScratch::for_spec(spec);
            scratch.outputs[0].fill(0x3C00); // FP16 1.0 (finite)
            scratch.outputs[1].fill(0x3800); // FP16 0.5 (finite)
            scratch.outputs[1][kv_len / 2] = 0x7E00; // poison only second output (kv) with NaN

            let mut hidden_buf = vec![SENTINEL_HIDDEN; hidden_len];
            let mut kv_buf = vec![SENTINEL_KV; kv_len];
            let mut outs = [
                TensorOut::new(c"hidden", &mut hidden_buf, hidden_rank, hidden_dims),
                TensorOut::new(c"kv", &mut kv_buf, 4, kv_dims),
            ];
            let out_order = resolve_tensor_indices(
                id,
                "output",
                outs.iter().map(|t| (t.name, t.rank, t.dims, t.data.len())),
                spec.outputs,
            )
            .unwrap();

            let err = scratch
                .unpack_outputs(id, spec.outputs, &mut outs, &out_order)
                .expect_err("non-finite second output must fail");
            assert!(
                err.contains(&format!("{id}.kv")) && err.contains("non-finite"),
                "{id}: unexpected err: {err}"
            );
            assert!(
                hidden_buf.iter().all(|&v| v == SENTINEL_HIDDEN),
                "{id}: hidden buffer was partially mutated despite non-finite kv"
            );
            assert!(
                kv_buf.iter().all(|&v| v == SENTINEL_KV),
                "{id}: kv buffer was partially mutated"
            );
        }
    }

    #[test]
    fn rejects_bad_batch_shapes_missing_duplicate_and_unknown_tensors() {
        let fp = [0x77; 16];
        let td = TempDir::new("bad_io");
        let backend = make_backend(&td.0, fp);
        let dit = backend
            .open_subgraph("ming.dit", &td.0, fp, PerfHint::Balanced)
            .unwrap();

        let latent = [0.0f32; 64];
        let time = [0.0f32; 1];
        let cond = [0.0f32; 896];
        let prev = [0.0f32; 64];
        let guid = [1.0f32; 1];
        let mut vel = [0.0f32; 64];

        let valid_ins = [
            TensorIn::new(c"latent", &latent, 3, [1, 1, 64, 0]),
            TensorIn::new(c"time", &time, 1, [1, 0, 0, 0]),
            TensorIn::new(c"condition", &cond, 3, [1, 1, 896, 0]),
            TensorIn::new(c"previous", &prev, 3, [1, 1, 64, 0]),
            TensorIn::new(c"guidance", &guid, 1, [1, 0, 0, 0]),
        ];

        // batch_size != 1
        let err = dit
            .run_raw(
                &valid_ins,
                &mut [TensorOut::new(c"velocity", &mut vel, 3, [1, 1, 64, 0])],
                &AccelRunParams::new(2, PerfHint::Balanced.to_abi()),
            )
            .unwrap_err();
        assert!(err.contains("batch_size=1"), "got: {err}");

        // Wrong rank on output
        let err = dit
            .run_raw(
                &valid_ins,
                &mut [TensorOut::new(c"velocity", &mut vel, 2, [1, 64, 0, 0])],
                &AccelRunParams::new(1, PerfHint::Balanced.to_abi()),
            )
            .unwrap_err();
        assert!(
            err.contains("output `velocity` expected rank 3, got 2"),
            "got: {err}"
        );

        // Missing input
        let err = dit
            .run_raw(
                &valid_ins[..4],
                &mut [TensorOut::new(c"velocity", &mut vel, 3, [1, 1, 64, 0])],
                &AccelRunParams::new(1, PerfHint::Balanced.to_abi()),
            )
            .unwrap_err();
        assert!(err.contains("expected 5 input tensor(s), got 4"), "got: {err}");

        // Duplicate input
        let dup_ins = [
            valid_ins[0],
            valid_ins[0],
            valid_ins[2],
            valid_ins[3],
            valid_ins[4],
        ];
        let err = dit
            .run_raw(
                &dup_ins,
                &mut [TensorOut::new(c"velocity", &mut vel, 3, [1, 1, 64, 0])],
                &AccelRunParams::new(1, PerfHint::Balanced.to_abi()),
            )
            .unwrap_err();
        assert!(err.contains("duplicate input tensor `latent`"), "got: {err}");

        // Unknown input
        let unk_ins = [
            valid_ins[0],
            TensorIn::new(c"bogus", &time, 1, [1, 0, 0, 0]),
            valid_ins[2],
            valid_ins[3],
            valid_ins[4],
        ];
        let err = dit
            .run_raw(
                &unk_ins,
                &mut [TensorOut::new(c"velocity", &mut vel, 3, [1, 1, 64, 0])],
                &AccelRunParams::new(1, PerfHint::Balanced.to_abi()),
            )
            .unwrap_err();
        assert!(err.contains("unexpected input tensor `bogus`"), "got: {err}");

        // Wrong data length
        let err = resolve_tensor_indices(
            "ming.dit",
            "input",
            [
                (c"latent", 3, [1, 1, 64, 0], 63),
                (c"time", 1, [1, 0, 0, 0], 1),
                (c"condition", 3, [1, 1, 896, 0], 896),
                (c"previous", 3, [1, 1, 64, 0], 64),
                (c"guidance", 1, [1, 0, 0, 0], 1),
            ]
            .into_iter(),
            SPEC_DIT.inputs,
        )
        .unwrap_err();
        assert!(
            err.contains("input `latent` expected len 64, got 63"),
            "got: {err}"
        );

        // Wrong wave5 output width
        let err = resolve_tensor_indices(
            "ming.wave5",
            "output",
            [(c"output", 2, [160, 896, 0, 0], 160 * 896)].into_iter(),
            SPEC_WAVE_LAST.outputs,
        )
        .unwrap_err();
        assert!(
            err.contains("output `output` dim[1] expected 3530, got 896"),
            "got: {err}"
        );
    }
}
