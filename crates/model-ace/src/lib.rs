//! Flash graphs are stateless to the backend. History belongs to a music session.
use std::{
    any::Any,
    collections::BTreeMap,
    ffi::CString,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};
use voice_contract::{CancelToken, TtsError};
use voice_hal::plugin_abi::{AccelPluginLibrary, AccelRunParams, TensorIn, TensorOut};
use voice_runtime::{
    AccelBackend, AccelBackendHealth, AccelTarget, CompiledSubgraph, LoadedModel, MemoryFootprint,
    NpuPolicy, PerfHint, PluginAccelBackend, ResidencyState,
};

#[derive(serde::Deserialize)]
struct Spec {
    source_sha256: String,
    inputs: BTreeMap<String, Vec<u32>>,
    outputs: BTreeMap<String, Vec<u32>>,
    #[serde(default)]
    pf_inputs: Option<BTreeMap<String, Vec<u32>>>,
    #[serde(default)]
    pf_outputs: Option<BTreeMap<String, Vec<u32>>>,
}
type Catalog = BTreeMap<String, Spec>;
struct Shape {
    name: CString,
    rank: u32,
    dims: [u32; 4],
    len: usize,
}
fn invalid(msg: &str) -> TtsError {
    TtsError::InvalidModel(msg.to_string())
}
impl Shape {
    fn parse(map: &BTreeMap<String, Vec<u32>>) -> Result<Self, TtsError> {
        let (name, d) = map
            .first_key_value()
            .ok_or_else(|| invalid("missing tensor"))?;
        if map.len() != 1 || !(1..=4).contains(&d.len()) || d.contains(&0) {
            return Err(invalid("unsupported shape"));
        }
        let len = d
            .iter()
            .try_fold(1usize, |a, &v| a.checked_mul(v as usize))
            .filter(|&l| l <= 16 * 1024 * 1024)
            .ok_or_else(|| invalid("oversize"))?;
        let mut dims = [0; 4];
        dims[..d.len()].copy_from_slice(d);
        Ok(Self {
            name: CString::new(name.as_str()).map_err(|_| invalid("tensor name"))?,
            dims,
            rank: d.len() as u32,
            len,
        })
    }
}
struct Graph {
    input: Option<Shape>,
    output: Option<Shape>,
    pf: Option<(Shape, Shape)>,
    recurrent: bool,
    handle: Arc<dyn CompiledSubgraph>,
}
type Graphs = BTreeMap<String, Graph>;
pub struct Flash {
    backend: Arc<dyn AccelBackend>,
    root: PathBuf,
    catalog: Catalog,
    graphs: Mutex<Option<Graphs>>,
}
impl Flash {
    pub fn open(root: &Path, ids: &[&str], arch: u16) -> Result<Self, TtsError> {
        let library =
            AccelPluginLibrary::load_qnn_for_arch(root, arch).map_err(TtsError::Internal)?;
        let target =
            AccelTarget::from_tag(&format!("qnn:v{arch}")).ok_or_else(|| invalid("target"))?;
        let backend = PluginAccelBackend::new(
            Arc::new(library),
            root.to_owned(),
            target,
            Arc::new(AccelBackendHealth::new()),
        );
        let mut catalog = Catalog::new();
        for &id in ids {
            if !id.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'.' || c == b'_')
                || id.contains("..")
                || id.is_empty()
            {
                return Err(invalid("unsafe graph id"));
            }
            let bytes = std::fs::read(root.join(id).join("audit.json"))
                .map_err(|e| invalid(&e.to_string()))?;
            let spec = serde_json::from_slice(&bytes).map_err(|e| invalid(&e.to_string()))?;
            catalog.insert(id.to_string(), spec);
        }
        Ok(Self {
            backend: Arc::new(backend),
            root: root.to_owned(),
            catalog,
            graphs: Mutex::new(None),
        })
    }
    pub fn run(&self, id: &str, x: &[f32], cancel: &CancelToken) -> Result<Vec<f32>, TtsError> {
        let mut output = Vec::new();
        self.run_into(id, x, &mut output, 0, cancel)?;
        Ok(output)
    }
    pub fn run_into(
        &self,
        id: &str,
        x: &[f32],
        y: &mut Vec<f32>,
        offset: usize,
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let guard = self.graphs.lock().map_err(|_| invalid("lock"))?;
        let g = guard
            .as_ref()
            .and_then(|m| m.get(id))
            .ok_or_else(|| invalid("graph not active"))?;
        let (gi, go) = match (&g.input, &g.output) {
            (Some(i), Some(o)) => (i, o),
            _ => return Err(invalid("graph requires run_recurrent")),
        };
        let (i, o) = if x.len() == gi.len {
            (gi, go)
        } else if let Some((pi, po)) = &g.pf {
            if x.len() == pi.len {
                (pi, po)
            } else {
                return Err(invalid("input length"));
            }
        } else {
            return Err(invalid("input length"));
        };
        if offset > y.len() {
            return Err(invalid("bad output offset"));
        }
        y.resize(
            o.len
                .checked_add(offset)
                .ok_or_else(|| invalid("output size overflow"))?,
            0.,
        );
        let perf = match std::env::var("ACE_PERF_HINT").as_deref() {
            Ok("burst") => PerfHint::Burst,
            Ok("balanced") => PerfHint::Balanced,
            _ => PerfHint::Sustained,
        };
        g.handle.run_guarded(
            id,
            &[TensorIn::new(&i.name, x, i.rank, i.dims)],
            &mut [TensorOut::new(&o.name, &mut y[offset..], o.rank, o.dims)],
            &AccelRunParams::new(1, perf.to_abi()),
            cancel,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_recurrent(
        &self,
        id: &str,
        hidden_in: &[f32],
        ctrl_in: &[f32],
        n: usize,
        slot: u32,
        pos: u32,
        hidden_out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let guard = self.graphs.lock().map_err(|_| invalid("lock"))?;
        let g = guard
            .as_ref()
            .and_then(|m| m.get(id))
            .ok_or_else(|| invalid("graph not active"))?;
        if !g.recurrent {
            return Err(invalid("graph is not recurrent stateful"));
        }
        let h_dim = hidden_in.len() / n.max(1);
        let c_dim = ctrl_in.len() / n.max(1);
        if n == 0 || hidden_in.len() != n * h_dim || ctrl_in.len() != n * c_dim || hidden_out.len() != n * h_dim {
            return Err(invalid("recurrent tensor length mismatch"));
        }
        let perf = match std::env::var("ACE_PERF_HINT").as_deref() {
            Ok("burst") => PerfHint::Burst,
            Ok("balanced") => PerfHint::Balanced,
            _ => PerfHint::Sustained,
        };
        let n_u = n as u32;
        let h_u = h_dim as u32;
        let c_u = c_dim as u32;
        let mut params = AccelRunParams::new(1, perf.to_abi());
        params.seq_pos = (slot << 24) | (pos & 0x00FF_FFFF);
        let h_in_name = CString::new("hidden_in").unwrap();
        let c_in_name = CString::new("ctrl_in").unwrap();
        let h_out_name = CString::new("hidden_out").unwrap();
        g.handle.run_guarded(
            id,
            &[
                TensorIn::new(&h_in_name, hidden_in, 2, [n_u, h_u, 0, 0]),
                TensorIn::new(&c_in_name, ctrl_in, 2, [n_u, c_u, 0, 0]),
            ],
            &mut [TensorOut::new(&h_out_name, hidden_out, 2, [n_u, h_u, 0, 0])],
            &params,
            cancel,
        )?;
        Ok(())
    }
}
impl LoadedModel for Flash {
    fn model_id(&self) -> &str {
        "ace-flash"
    }
    fn arch(&self) -> &str {
        "ace_music"
    }
    fn npu_policy(&self) -> NpuPolicy {
        NpuPolicy::ExclusiveNpu
    }
    fn residency(&self) -> ResidencyState {
        if self.graphs.lock().is_ok_and(|m| m.is_some()) {
            ResidencyState::Active
        } else {
            ResidencyState::Parked
        }
    }
    fn memory_footprint(&self) -> MemoryFootprint {
        MemoryFootprint::default()
    }
    fn park_npu(&self) -> Result<(), TtsError> {
        self.graphs.lock().map_err(|_| invalid("lock"))?.take();
        Ok(())
    }
    fn activate_npu(&self) -> Result<(), TtsError> {
        let mut guard = self.graphs.lock().map_err(|_| invalid("lock"))?;
        if guard.is_some() {
            return Ok(());
        }
        let mut graphs = Graphs::new();
        for (name, s) in &self.catalog {
            let mut fp = [0; 16];
            if s.source_sha256.len() != 64
                || !s.source_sha256.bytes().all(|c| c.is_ascii_hexdigit())
            {
                return Err(invalid("source digest"));
            }
            for (i, v) in fp.iter_mut().enumerate() {
                *v = u8::from_str_radix(&s.source_sha256[i * 2..i * 2 + 2], 16)
                    .map_err(|_| invalid("digest"))?;
            }
            let recurrent = s.inputs.contains_key("gdn_in")
                && s.inputs.contains_key("k_in")
                && s.inputs.contains_key("v_in");
            let (input, output, pf) = if recurrent {
                (None, None, None)
            } else {
                let input = Some(Shape::parse(&s.inputs)?);
                let output = Some(Shape::parse(&s.outputs)?);
                let pf = match (&s.pf_inputs, &s.pf_outputs) {
                    (Some(pi), Some(po)) => Some((Shape::parse(pi)?, Shape::parse(po)?)),
                    (None, None) => None,
                    _ => return Err(invalid("incomplete pf spec")),
                };
                (input, output, pf)
            };
            let perf_open = match std::env::var("ACE_PERF_HINT").as_deref() {
                Ok("burst") => PerfHint::Burst,
                Ok("balanced") => PerfHint::Balanced,
                _ => PerfHint::Sustained,
            };
            let handle =
                self.backend
                    .open_subgraph(name, &self.root.join(name), fp, perf_open)?;
            graphs.insert(
                name.clone(),
                Graph {
                    input,
                    output,
                    pf,
                    recurrent,
                    handle,
                },
            );
        }
        *guard = Some(graphs);
        Ok(())
    }
    fn is_healthy(&self) -> bool {
        !self.backend.health().is_poisoned()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn into_any_arc(self: Arc<Self>) -> Arc<dyn Any + Send + Sync> {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_malformed_boundary() {
        for d in [vec![], vec![0], vec![1; 5], vec![u32::MAX; 4]] {
            assert!(Shape::parse(&BTreeMap::from([("x".into(), d)])).is_err());
        }
    }
    #[test]
    fn stereo_output_layout() {
        let shape = Shape::parse(&BTreeMap::from([(
            "spectrum".into(),
            vec![2, 2, 512, 2048],
        )]))
        .unwrap();
        assert_eq!(shape.len, 4194304);
    }
}
