//! Canonical Full-NPU block-wise W8A16 24-layer LM decode (`ming.dec0..5`).
//!
//! Static tensor contract per 4-layer shard (default `CAPACITY = 383`):
//! - Inputs:
//!   - `x`: `[1, 896]`
//!   - `past`: `[1, 16, capacity, 64]` (4 layers × K/V × 2 KV heads)
//!   - `cos`: `[1, 64]`
//!   - `sin`: `[1, 64]`
//!   - `mask`: `[1, 1, 1, capacity + 1]` (`0.0` for `0..pos`, `-10000.0` for `pos..capacity`, `0.0` at `capacity`)
//! - Outputs:
//!   - `hidden`: `[1, 896]`
//!   - `kv`: `[1, 16, 1, 64]`
//!
//! Commits are strictly transactional: all 6 shards must succeed without cancellation before
//! new KV slices become visible in `DecodeScratch`.

use super::{Hidden, Path, TtsError};
use std::sync::Arc;
use voice_contract::CancelToken;
use voice_hal::plugin_abi::{AccelRunParams, TensorIn, TensorOut};
use voice_nn::KvCache;
use voice_runtime::accel::{
    read_bundle_manifest_subgraphs, AccelBackend, AccelBackendHealth, CompiledSubgraph, PerfHint,
};

pub(super) const CAPACITY: usize = 383;
const GROUPS: usize = 6;
const LAYERS_PER_GROUP: usize = 4;
const HEADS: usize = 16;
const HEAD_DIM: usize = 64;
const WIDTH: usize = 896;
const MASK_NEG: f32 = -10_000.0;
const ROPE_THETA: f64 = 1e6;

pub(super) struct DecodeScratch {
    capacity: usize,
    /// Flat `[GROUPS, HEADS, capacity, HEAD_DIM]` past KV cache laid out for zero-copy input binding.
    past: Vec<f32>,
    /// Reusable ping-pong hidden buffers and causal mask.
    x_a: Hidden,
    x_b: Hidden,
    cos: [f32; HEAD_DIM],
    sin: [f32; HEAD_DIM],
    mask: Vec<f32>,
    /// Staging buffers for all 6 shards' newly generated KV rows so cancellation never partially commits.
    kv_out: Box<[[f32; HEADS * HEAD_DIM]; GROUPS]>,
    len: usize,
    dirty_len: usize,
}

impl DecodeScratch {
    pub(super) fn new(capacity: usize) -> Self {
        let slice_len = HEADS * capacity * HEAD_DIM;
        Self {
            capacity,
            past: vec![0.0; GROUPS * slice_len],
            x_a: [0.0; WIDTH],
            x_b: [0.0; WIDTH],
            cos: [0.0; HEAD_DIM],
            sin: [0.0; HEAD_DIM],
            mask: vec![0.0; capacity + 1],
            kv_out: Box::new([[0.0; HEADS * HEAD_DIM]; GROUPS]),
            len: 0,
            dirty_len: 0,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }

    pub(super) fn ensure_capacity(&mut self, capacity: usize) {
        if self.capacity == capacity {
            return;
        }
        *self = Self::new(capacity);
    }

    /// Zero any previously written `[from..dirty_len]` tail slots so stale values never enter FP16 attention.
    fn clear_tail(&mut self, from: usize) {
        if from >= self.dirty_len {
            return;
        }
        let end = self.dirty_len.min(self.capacity);
        let cap = self.capacity;
        for grp in 0..GROUPS {
            let grp_base = grp * HEADS * cap * HEAD_DIM;
            for head in 0..HEADS {
                let start = grp_base + (head * cap + from) * HEAD_DIM;
                let stop = grp_base + (head * cap + end) * HEAD_DIM;
                self.past[start..stop].fill(0.0);
            }
        }
        self.dirty_len = from;
    }

    pub(super) fn reset(&mut self) {
        self.clear_tail(0);
        self.len = 0;
    }

    pub(super) fn heap_bytes(&self) -> u64 {
        let f32_bytes = std::mem::size_of::<f32>();
        ((self.past.capacity() + self.mask.capacity() + GROUPS * HEADS * HEAD_DIM) * f32_bytes)
            as u64
    }

    /// Populate `[0..n)` from CPU `KvCache` (`[layer][K/V][time, head, dim]`) into HTP layout
    /// (`[group, head, time, dim]`) and zero any stale tail from earlier requests.
    pub(super) fn import_from_cache(&mut self, cache: &KvCache, n: usize) -> Result<(), TtsError> {
        if n > cache.len() || n > self.capacity || cache.num_layers() != GROUPS * LAYERS_PER_GROUP {
            return Err(TtsError::InvalidArgument(
                "incompatible Ming KV cache layout for NPU decode import".into(),
            ));
        }
        let cap = self.capacity;
        for grp in 0..GROUPS {
            let grp_base = grp * HEADS * cap * HEAD_DIM;
            for layer in 0..LAYERS_PER_GROUP {
                let (k, v) = cache.layer(grp * LAYERS_PER_GROUP + layer);
                for (kind, src) in [k, v].into_iter().enumerate() {
                    for kv_head in 0..2 {
                        let h = (layer * 2 + kind) * 2 + kv_head;
                        let dst_head = grp_base + h * cap * HEAD_DIM;
                        for t in 0..n {
                            let src_off = t * 128 + kv_head * HEAD_DIM;
                            let dst_off = dst_head + t * HEAD_DIM;
                            self.past[dst_off..dst_off + HEAD_DIM]
                                .copy_from_slice(&src[src_off..src_off + HEAD_DIM]);
                        }
                    }
                }
            }
        }
        self.dirty_len = self.dirty_len.max(n);
        self.clear_tail(n);
        self.len = n;
        Ok(())
    }

    /// Copy `[0..len)` back into CPU `KvCache` so rare chunks exceeding `capacity` can continue sequentially.
    pub(super) fn export_to_cache(&self, cache: &mut KvCache) -> Result<(), TtsError> {
        let n = self.len;
        if cache.num_layers() != GROUPS * LAYERS_PER_GROUP || cache.kv_dim() != 128 {
            return Err(TtsError::InvalidArgument(
                "incompatible Ming KV cache layout for NPU decode export".into(),
            ));
        }
        cache.ensure_capacity(n);
        let cap = self.capacity;
        for grp in 0..GROUPS {
            let grp_base = grp * HEADS * cap * HEAD_DIM;
            for layer in 0..LAYERS_PER_GROUP {
                let (k, v) = cache.layer_mut(grp * LAYERS_PER_GROUP + layer);
                for (kind, dst) in [k, v].into_iter().enumerate() {
                    for kv_head in 0..2 {
                        let h = (layer * 2 + kind) * 2 + kv_head;
                        let src_head = grp_base + h * cap * HEAD_DIM;
                        for t in 0..n {
                            let src_off = src_head + t * HEAD_DIM;
                            let dst_off = t * 128 + kv_head * HEAD_DIM;
                            dst[dst_off..dst_off + HEAD_DIM]
                                .copy_from_slice(&self.past[src_off..src_off + HEAD_DIM]);
                        }
                    }
                }
            }
        }
        cache.set_len(n);
        Ok(())
    }
}

impl Default for DecodeScratch {
    fn default() -> Self {
        Self::new(CAPACITY)
    }
}

pub(super) fn fill_rope_cs(pos: usize, cos: &mut [f32; HEAD_DIM], sin: &mut [f32; HEAD_DIM]) {
    let half = HEAD_DIM / 2;
    for i in 0..half {
        let angle = (pos as f64) * ROPE_THETA.powf(-(i as f64) / half as f64);
        let c = angle.cos() as f32;
        let s = angle.sin() as f32;
        cos[i] = c;
        cos[i + half] = c;
        sin[i] = s;
        sin[i + half] = s;
    }
}

pub(super) fn fill_mask(pos: usize, capacity: usize, mask: &mut [f32]) {
    debug_assert!(pos < capacity && mask.len() == capacity + 1);
    mask[..pos].fill(0.0);
    mask[pos..capacity].fill(MASK_NEG);
    mask[capacity] = 0.0;
}

pub(super) struct Decode {
    graphs: Vec<Arc<dyn CompiledSubgraph>>,
    lm_health: Arc<AccelBackendHealth>,
    capacity: usize,
}

impl Decode {
    /// Open all 6 required `ming.dec0..5` subgraphs. Fails closed on missing manifest or shard.
    #[cfg(test)]
    pub fn open(
        backend: &dyn AccelBackend,
        dir: &Path,
        fp: [u8; 16],
        hint: PerfHint,
    ) -> Result<Self, TtsError> {
        Self::open_with_capacity(backend, dir, fp, hint, CAPACITY)
    }

    #[cfg(test)]
    pub(super) fn open_with_capacity(
        backend: &dyn AccelBackend,
        dir: &Path,
        fp: [u8; 16],
        hint: PerfHint,
        capacity: usize,
    ) -> Result<Self, TtsError> {
        Self::open_with_health(
            backend,
            dir,
            fp,
            hint,
            capacity,
            Arc::new(AccelBackendHealth::new()),
        )
    }

    pub(super) fn open_with_health(
        backend: &dyn AccelBackend,
        dir: &Path,
        fp: [u8; 16],
        hint: PerfHint,
        capacity: usize,
        lm_health: Arc<AccelBackendHealth>,
    ) -> Result<Self, TtsError> {
        if capacity == 0 {
            return Err(TtsError::InvalidModel(
                "Ming decode capacity must be > 0".into(),
            ));
        }
        let names = read_bundle_manifest_subgraphs(dir, &[])
            .ok_or_else(|| TtsError::InvalidModel("missing Ming graph catalog".into()))?;
        let mut graphs = Vec::with_capacity(GROUPS);
        for i in 0..GROUPS {
            let name = format!("ming.dec{i}");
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
            capacity,
        })
    }

    pub(super) fn capacity(&self) -> usize {
        self.capacity
    }

    /// Run one autoregressive 24-layer step on HTP with transactional KV commit.
    pub(super) fn step(
        &self,
        scratch: &mut DecodeScratch,
        x_in: Hidden,
        pos: usize,
        hint: PerfHint,
        cancel: &CancelToken,
    ) -> Result<Hidden, TtsError> {
        let cap = self.capacity;
        if pos >= cap || scratch.capacity != cap || scratch.len != pos {
            return Err(TtsError::InvalidArgument(format!(
                "Ming NPU decode position mismatch: pos={pos}, len={}, cap={cap}",
                scratch.len
            )));
        }
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }

        fill_rope_cs(pos, &mut scratch.cos, &mut scratch.sin);
        fill_mask(pos, cap, &mut scratch.mask);
        scratch.x_a = x_in;

        let slice_len = HEADS * cap * HEAD_DIM;
        let x_shape = [1, WIDTH as u32, 0, 0];
        let past_shape = [1, HEADS as u32, cap as u32, HEAD_DIM as u32];
        let cs_shape = [1, HEAD_DIM as u32, 0, 0];
        let mask_shape = [1, 1, 1, (cap + 1) as u32];
        let kv_shape = [1, HEADS as u32, 1, HEAD_DIM as u32];
        let params = AccelRunParams::new(1, hint.to_abi());

        for (grp, graph) in self.graphs.iter().enumerate() {
            let (in_x, out_x): (&[f32], &mut [f32]) = if grp % 2 == 0 {
                (&scratch.x_a, &mut scratch.x_b)
            } else {
                (&scratch.x_b, &mut scratch.x_a)
            };
            let past_slice = &scratch.past[grp * slice_len..(grp + 1) * slice_len];
            crate::run_lm_shard_isolated(
                graph.as_ref(),
                &self.lm_health,
                "ming.dec",
                &[
                    TensorIn::new(c"x", in_x, 2, x_shape),
                    TensorIn::new(c"past", past_slice, 4, past_shape),
                    TensorIn::new(c"cos", &scratch.cos, 2, cs_shape),
                    TensorIn::new(c"sin", &scratch.sin, 2, cs_shape),
                    TensorIn::new(c"mask", &scratch.mask, 4, mask_shape),
                ],
                &mut [
                    TensorOut::new(c"hidden", out_x, 2, x_shape),
                    TensorOut::new(c"kv", &mut scratch.kv_out[grp], 4, kv_shape),
                ],
                &params,
                cancel,
            )?;
        }

        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }

        // Commit all 6 shards atomically after the full 24-layer pass succeeds.
        for grp in 0..GROUPS {
            let grp_base = grp * slice_len;
            for head in 0..HEADS {
                let dst = grp_base + (head * cap + pos) * HEAD_DIM;
                let src = head * HEAD_DIM;
                scratch.past[dst..dst + HEAD_DIM]
                    .copy_from_slice(&scratch.kv_out[grp][src..src + HEAD_DIM]);
            }
        }
        scratch.len = pos + 1;
        scratch.dirty_len = scratch.dirty_len.max(pos + 1);
        // GROUPS is even (6), so shard 5 writes the final hidden state into `x_a`.
        Ok(scratch.x_a)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use voice_hal::plugin_abi::AccelInfo;
    use voice_runtime::accel::AccelBackendHealth;

    struct MockDecShard {
        grp: usize,
        health: Arc<AccelBackendHealth>,
        cancel_on_shard: Option<(usize, CancelToken)>,
        seen_hints: Arc<Mutex<Vec<u32>>>,
    }

    impl CompiledSubgraph for MockDecShard {
        fn subgraph_id(&self) -> &str {
            "mock.dec"
        }
        fn backend_name(&self) -> &str {
            "mock"
        }
        fn info(&self) -> &AccelInfo {
            unreachable!()
        }
        fn health(&self) -> &Arc<AccelBackendHealth> {
            &self.health
        }
        fn run_raw(
            &self,
            inputs: &[TensorIn],
            outputs: &mut [TensorOut],
            params: &AccelRunParams,
        ) -> Result<(), String> {
            assert_eq!(inputs[0].name, c"x");
            assert_eq!(inputs[1].name, c"past");
            assert_eq!(inputs[2].name, c"cos");
            assert_eq!(inputs[3].name, c"sin");
            assert_eq!(inputs[4].name, c"mask");
            assert_eq!(outputs[0].name, c"hidden");
            assert_eq!(outputs[1].name, c"kv");
            self.seen_hints.lock().unwrap().push(params.perf_hint);
            for (dst, &src) in outputs[0].data.iter_mut().zip(inputs[0].data) {
                *dst = src + 1.0;
            }
            outputs[1].data.fill((self.grp + 1) as f32);
            if let Some((target, token)) = &self.cancel_on_shard {
                if self.grp == *target {
                    token.cancel();
                }
            }
            Ok(())
        }
    }

    fn make_mock_decode(
        cap: usize,
        cancel_on_shard: Option<(usize, CancelToken)>,
    ) -> (Decode, Arc<Mutex<Vec<u32>>>) {
        let health = Arc::new(AccelBackendHealth::new());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let graphs = (0..GROUPS)
            .map(|grp| {
                Arc::new(MockDecShard {
                    grp,
                    health: health.clone(),
                    cancel_on_shard: cancel_on_shard.clone(),
                    seen_hints: seen.clone(),
                }) as Arc<dyn CompiledSubgraph>
            })
            .collect();
        (
            Decode {
                graphs,
                lm_health: Arc::new(AccelBackendHealth::new()),
                capacity: cap,
            },
            seen,
        )
    }

    #[test]
    fn decode_step_round_trips_kv_and_honors_eco_hint() {
        let cap = 8;
        let (dec, hints) = make_mock_decode(cap, None);
        let mut scratch = DecodeScratch::new(cap);
        let mut cache = KvCache::new(24, 128, cap);
        for l in 0..24 {
            let (k, v) = cache.layer_mut(l);
            for t in 0..3 {
                for j in 0..128 {
                    k[t * 128 + j] = (l * 1000 + t * 100 + j) as f32;
                    v[t * 128 + j] = -k[t * 128 + j];
                }
            }
        }
        cache.set_len(3);
        scratch.import_from_cache(&cache, 3).unwrap();
        assert_eq!(scratch.len(), 3);

        let y = dec
            .step(&mut scratch, [0.5; WIDTH], 3, PerfHint::Eco, &CancelToken::new())
            .unwrap();
        assert_eq!(y, [6.5; WIDTH]);
        assert_eq!(scratch.len(), 4);
        assert_eq!(*hints.lock().unwrap(), [PerfHint::Eco.to_abi().as_u32(); GROUPS]);

        // Export back into CPU cache and verify old positions + newly committed position match.
        let mut exported = KvCache::new(24, 128, cap);
        scratch.export_to_cache(&mut exported).unwrap();
        assert_eq!(exported.len(), 4);
        for l in 0..24 {
            let (ke, ve) = exported.layer(l);
            let (ko, vo) = cache.layer(l);
            assert_eq!(&ke[..3 * 128], &ko[..3 * 128]);
            assert_eq!(&ve[..3 * 128], &vo[..3 * 128]);
            let expected_grp = (l / LAYERS_PER_GROUP + 1) as f32;
            assert!(ke[3 * 128..4 * 128].iter().all(|&x| x == expected_grp));
            assert!(ve[3 * 128..4 * 128].iter().all(|&x| x == expected_grp));
        }

        // Next shorter request zeroes stale tail slots cleanly.
        cache.set_len(1);
        scratch.import_from_cache(&cache, 1).unwrap();
        assert_eq!(scratch.len(), 1);
        for grp in 0..GROUPS {
            let base = grp * HEADS * cap * HEAD_DIM;
            for head in 0..HEADS {
                let start = base + (head * cap + 1) * HEAD_DIM;
                let stop = base + (head + 1) * cap * HEAD_DIM;
                assert!(scratch.past[start..stop].iter().all(|&v| v == 0.0));
            }
        }
    }

    #[test]
    fn decode_cancel_mid_shard_leaves_kv_uncommitted_and_bounds_fail_closed() {
        let cap = 6;
        let cancel = CancelToken::new();
        let (dec, _) = make_mock_decode(cap, Some((3, cancel.clone())));
        let mut scratch = DecodeScratch::new(cap);
        let res = dec.step(&mut scratch, [1.0; WIDTH], 0, PerfHint::Eco, &cancel);
        assert!(matches!(res, Err(TtsError::Cancelled)));
        assert_eq!(scratch.len(), 0);
        assert!(scratch.past.iter().all(|&v| v == 0.0));

        // Position at or beyond capacity is rejected cleanly.
        let (dec_ok, _) = make_mock_decode(cap, None);
        scratch.len = cap;
        assert!(matches!(
            dec_ok.step(&mut scratch, [0.0; WIDTH], cap, PerfHint::Eco, &CancelToken::new()),
            Err(TtsError::InvalidArgument(_))
        ));
    }
}
