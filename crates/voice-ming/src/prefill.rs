//! Required fixed-size causal prompt prefill (`ming.prefill0..5`). Only real positions enter the CPU cache.
use super::*;
use std::{collections::HashMap, sync::Mutex};
use voice_nn::KvCache;
use voice_runtime::accel::{read_bundle_manifest_subgraphs, AccelBackendHealth};

// The initial system tokens include a residual above FP16 range. Keep this
// region in the CPU backbone and pass only its K/V to the accelerator.
const P: usize = 40;
const S: usize = 128;
pub(super) const PREFIX_LEN: usize = P;
pub(super) const WINDOW_LEN: usize = S;
const GROUPS: usize = 6;
const WIDTH: usize = 896;

pub(super) struct Prefill {
    graphs: Vec<Arc<dyn CompiledSubgraph>>,
    lm_health: Arc<AccelBackendHealth>,
    prefixes: Mutex<HashMap<String, Arc<Vec<f32>>>>,
}

fn prefix_rows(cache: &KvCache) -> Vec<f32> {
    let mut data = Vec::with_capacity(GROUPS * 16 * P * 64);
    for layer in 0..24 {
        let (k, v) = cache.layer(layer);
        for rows in [k, v] {
            for h in [0, 64] {
                for t in 0..P {
                    data.extend_from_slice(&rows[t * 128 + h..t * 128 + h + 64]);
                }
            }
        }
    }
    data
}

fn import_group(
    cache: &mut KvCache,
    group: usize,
    start: usize,
    width: usize,
    n: usize,
    kv: &[f32],
) {
    // Graph [layer, K/V, head, time, dim] -> CPU [layer][K/V][time, head, dim].
    for layer in 0..4 {
        let (k, v) = cache.layer_mut(group * 4 + layer);
        for (kind, dst) in [k, v].into_iter().enumerate() {
            for head in 0..2 {
                let base = ((layer * 2 + kind) * 2 + head) * width * 64;
                for t in 0..n {
                    let idx = (start + t) * 128 + head * 64;
                    dst[idx..idx + 64].copy_from_slice(&kv[base + t * 64..base + (t + 1) * 64]);
                }
            }
        }
    }
}

impl Prefill {
    /// Open all 6 required `ming.prefill0..5` subgraphs. Fails closed on missing manifest or shard.
    #[cfg(test)]
    pub fn open(
        backend: &dyn AccelBackend,
        dir: &Path,
        fp: [u8; 16],
        hint: PerfHint,
    ) -> Result<Self, TtsError> {
        Self::open_with_health(
            backend,
            dir,
            fp,
            hint,
            Arc::new(AccelBackendHealth::new()),
        )
    }

    pub(super) fn open_with_health(
        backend: &dyn AccelBackend,
        dir: &Path,
        fp: [u8; 16],
        hint: PerfHint,
        lm_health: Arc<AccelBackendHealth>,
    ) -> Result<Self, TtsError> {
        let names = read_bundle_manifest_subgraphs(dir, &[])
            .ok_or_else(|| TtsError::InvalidModel("missing Ming graph catalog".into()))?;
        let mut graphs = Vec::with_capacity(GROUPS);
        for i in 0..GROUPS {
            let name = format!("ming.prefill{i}");
            if !names.contains(&name) {
                return Err(TtsError::InvalidModel(format!(
                    "incomplete Ming Full-NPU bundle: missing {name}"
                )));
            }
            graphs.push(backend.open_subgraph(&name, dir, fp, hint)?);
        }
        Ok(Self {
            graphs,
            lm_health,
            prefixes: Mutex::new(HashMap::new()),
        })
    }

    pub(super) fn has_cached_prefix(&self, voice_id: &str) -> bool {
        self.prefixes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(voice_id)
    }

    #[cfg(test)]
    pub(super) fn seed_prefix_for_test(&self, voice_id: &str, rows: Vec<f32>) {
        assert_eq!(rows.len(), GROUPS * 16 * P * 64);
        self.prefixes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(voice_id.to_string(), Arc::new(rows));
    }

    pub fn cached_prefix_bytes(&self) -> u64 {
        self.prefixes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|v| (v.len() * std::mem::size_of::<f32>()) as u64)
            .sum()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        voice_id: &str,
        prompt: &[Hidden],
        lm: &super::backbone::Backbone<'_>,
        cpu: &voice_nn::PoolCpuBackend<'_>,
        state: &mut super::backbone::State,
        hint: PerfHint,
        cancel: &CancelToken,
    ) -> Result<Hidden, TtsError> {
        if lm.prefix_len_for(voice_id)? < P || prompt.len() <= P {
            return Err(TtsError::InvalidModel("incompatible prefill prefix".into()));
        }
        let cached = self
            .prefixes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(voice_id)
            .cloned();
        let prefix = match cached {
            Some(p) => p,
            None => {
                state.cache.reset();
                lm.prefill_batch(cpu, state, &prompt[..P], cancel)?;
                let rows = prefix_rows(&state.cache);
                if !rows.iter().all(|v| v.is_finite()) {
                    return Err(TtsError::Internal("non-finite Ming prefix KV".into()));
                }
                let arc = Arc::new(rows);
                self.prefixes
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .entry(voice_id.to_string())
                    .or_insert_with(|| Arc::clone(&arc))
                    .clone()
            }
        };
        let prompt = &prompt[P..];
        let n = prompt.len().min(S);
        let pad_tok = prompt[n - 1];
        let (cache, scratch) = state.cache_and_prefill();
        scratch.x.resize(S, [0.; WIDTH]);
        scratch.x[..n].copy_from_slice(&prompt[..n]);
        scratch.x[n..S].fill(pad_tok);
        scratch.y.resize(S, [0.; WIDTH]);
        scratch.kv.resize(16 * S * 64, 0.0);
        let shape = [S as u32, WIDTH as u32, 0, 0];
        let params = AccelRunParams::new(1, hint.to_abi());
        cache.reset();
        cache.ensure_capacity(P + n);
        for (group, graph) in self.graphs.iter().enumerate() {
            let past = &prefix[group * 16 * P * 64..(group + 1) * 16 * P * 64];
            crate::run_lm_shard_isolated(
                graph.as_ref(),
                &self.lm_health,
                "ming.prefill",
                &[
                    TensorIn::new(c"input", scratch.x.as_flattened(), 2, shape),
                    TensorIn::new(c"past", past, 4, [1, 16, P as u32, 64]),
                ],
                &mut [
                    TensorOut::new(c"hidden", scratch.y.as_flattened_mut(), 2, shape),
                    TensorOut::new(c"kv", &mut scratch.kv, 4, [1, 16, S as u32, 64]),
                ],
                &params,
                cancel,
            )?;
            import_group(cache, group, 0, P, P, past);
            import_group(cache, group, P, S, n, &scratch.kv);
            std::mem::swap(&mut scratch.x, &mut scratch.y);
        }
        cache.set_len(P + n);
        let out = scratch.x[n - 1];
        if !out.iter().all(|v| v.is_finite()) {
            self.lm_health.poison();
            return Err(TtsError::Internal("non-finite Ming prefill output".into()));
        }
        Ok(out)
    }
}

#[test]
fn transposes_both_heads_without_committing_padding() {
    let mut cache = KvCache::new(24, 128, P + S);
    let kv: Vec<_> = (0..16 * S * 64).map(|i| i as f32).collect();
    import_group(&mut cache, 5, P, S, 119, &kv);
    assert_eq!(cache.len(), 0);
    let (k, v) = cache.layer_mut(23);
    assert_eq!(k[158 * 128 + 63], kv[(12 * S + 118) * 64 + 63]);
    assert_eq!(v[158 * 128 + 64], kv[(15 * S + 118) * 64]);
    assert_eq!(v[159 * 128], 0.);
}

#[test]
fn prefix_round_trip_preserves_every_layer_and_position() {
    let mut source = KvCache::new(24, 128, P);
    for i in 0..24 {
        let (k, v) = source.layer_mut(i);
        for j in 0..P * 128 {
            k[j] = (i * P * 128 + j) as f32;
            v[j] = -k[j];
        }
    }
    source.set_len(P);
    let rows = prefix_rows(&source);
    let mut dst = KvCache::new(24, 128, P);
    for (group, past) in rows.as_chunks::<{ 16 * P * 64 }>().0.iter().enumerate() {
        import_group(&mut dst, group, 0, P, P, past);
    }
    dst.set_len(P);
    for i in 0..24 {
        assert_eq!(source.layer(i), dst.layer(i));
    }
}
