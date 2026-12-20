//! KV-cache primitives: growable F32 [`KvCache`] and head-major BF16 [`HeadMajorBf16Kv`].

use voice_contract::TtsError;

/// Growable, layer-major F32 KV cache (`[num_layers][cap * kv_dim]`).
pub struct KvCache {
    num_layers: usize,
    kv_dim: usize,
    cap: usize,
    len: usize,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl KvCache {
    pub fn new(num_layers: usize, kv_dim: usize, initial_cap: usize) -> Self {
        let cap = initial_cap.max(64);
        let elems = cap
            .checked_mul(kv_dim)
            .expect("KvCache initial capacity overflow");
        let k = (0..num_layers).map(|_| vec![0.0f32; elems]).collect();
        let v = (0..num_layers).map(|_| vec![0.0f32; elems]).collect();
        Self {
            num_layers,
            kv_dim,
            cap,
            len: 0,
            k,
            v,
        }
    }

    #[inline]
    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    #[inline]
    pub fn kv_dim(&self) -> usize {
        self.kv_dim
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.cap
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn reset(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub fn truncate(&mut self, new_len: usize) {
        if new_len < self.len {
            self.len = new_len;
        }
    }

    #[inline]
    pub fn set_len(&mut self, pos: usize) {
        assert!(
            pos <= self.cap,
            "KvCache::set_len({pos}) exceeds capacity {}",
            self.cap
        );
        self.len = pos;
    }

    #[inline]
    pub fn advance(&mut self, delta: usize) {
        let next = self
            .len
            .checked_add(delta)
            .expect("KvCache::advance overflow");
        assert!(
            next <= self.cap,
            "KvCache::advance({delta}) from {} exceeds capacity {}",
            self.len,
            self.cap
        );
        self.len = next;
    }

    pub fn ensure_capacity(&mut self, needed: usize) {
        if needed <= self.cap {
            return;
        }
        let new_cap = self.cap.saturating_mul(2).max(needed);
        let new_elems = new_cap
            .checked_mul(self.kv_dim)
            .expect("KvCache capacity overflow");
        for l in 0..self.num_layers {
            self.k[l].resize(new_elems, 0.0);
            self.v[l].resize(new_elems, 0.0);
        }
        self.cap = new_cap;
    }

    /// Borrow populated `(K, V)` slices of length `self.len() * self.kv_dim()` for `layer`.
    #[inline]
    pub fn layer(&self, layer: usize) -> (&[f32], &[f32]) {
        self.layer_slices(layer, self.len)
    }

    /// Borrow read-only `(K, V)` slices covering `positions` slots (`positions * kv_dim` elements)
    /// for `layer`. Allows multi-threaded shared reads of freshly written slots before `advance`.
    #[inline]
    pub fn layer_slices(&self, layer: usize, positions: usize) -> (&[f32], &[f32]) {
        assert!(
            positions <= self.cap,
            "KvCache::layer_slices({positions}) exceeds capacity {}",
            self.cap
        );
        let used = positions * self.kv_dim;
        (&self.k[layer][..used], &self.v[layer][..used])
    }

    /// Borrow full-capacity `(K, V)` backing slices of length `self.capacity() * self.kv_dim()`
    /// for in-place writes and causal attention reads.
    #[inline]
    pub fn layer_mut(&mut self, layer: usize) -> (&mut [f32], &mut [f32]) {
        (&mut self.k[layer], &mut self.v[layer])
    }

    /// Copy one token's `(k, v)` vectors (`len == kv_dim`) into `layer` at sequence slot `pos`.
    #[inline]
    pub fn write_token(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) {
        assert!(
            pos < self.cap,
            "KvCache::write_token pos {pos} >= capacity {}",
            self.cap
        );
        assert_eq!(k.len(), self.kv_dim, "KvCache::write_token k length mismatch");
        assert_eq!(v.len(), self.kv_dim, "KvCache::write_token v length mismatch");
        let off = pos * self.kv_dim;
        self.k[layer][off..off + self.kv_dim].copy_from_slice(k);
        self.v[layer][off..off + self.kv_dim].copy_from_slice(v);
    }
}

/// Immutable head-major BF16 KV cache (`[num_layers][kv_heads * len * head_dim]`), optimized for
/// half-bandwidth static prefix KV reuse.
pub struct HeadMajorBf16Kv {
    len: usize,
    kv_heads: usize,
    head_dim: usize,
    k: Vec<Vec<u16>>,
    v: Vec<Vec<u16>>,
}

impl HeadMajorBf16Kv {
    pub fn from_layers(
        len: usize,
        kv_heads: usize,
        head_dim: usize,
        k: Vec<Vec<u16>>,
        v: Vec<Vec<u16>>,
    ) -> Result<Self, TtsError> {
        if k.len() != v.len() {
            return Err(TtsError::InvalidArgument(format!(
                "HeadMajorBf16Kv layer count mismatch: k={} v={}",
                k.len(),
                v.len()
            )));
        }
        if kv_heads == 0 || head_dim == 0 {
            return Err(TtsError::InvalidArgument(format!(
                "HeadMajorBf16Kv invalid dimensions: kv_heads={kv_heads} head_dim={head_dim}"
            )));
        }
        let expected = kv_heads
            .checked_mul(len)
            .and_then(|n| n.checked_mul(head_dim))
            .ok_or_else(|| {
                TtsError::InvalidArgument("HeadMajorBf16Kv element count overflow".into())
            })?;
        for (l, (kl, vl)) in k.iter().zip(v.iter()).enumerate() {
            if kl.len() != expected || vl.len() != expected {
                return Err(TtsError::InvalidArgument(format!(
                    "HeadMajorBf16Kv layer {l} len mismatch: k={} v={} expected={expected}",
                    kl.len(),
                    vl.len()
                )));
            }
        }
        Ok(Self {
            len,
            kv_heads,
            head_dim,
            k,
            v,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn num_layers(&self) -> usize {
        self.k.len()
    }

    #[inline]
    pub fn kv_heads(&self) -> usize {
        self.kv_heads
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    #[inline]
    pub fn layer(&self, layer: usize) -> (&[u16], &[u16]) {
        (&self.k[layer], &self.v[layer])
    }

    #[inline]
    pub fn layer_head(&self, layer: usize, kv_head: usize) -> (&[u16], &[u16]) {
        assert!(
            kv_head < self.kv_heads,
            "HeadMajorBf16Kv kv_head {kv_head} out of range ({})",
            self.kv_heads
        );
        let head_stride = self.len * self.head_dim;
        let start = kv_head * head_stride;
        let end = start + head_stride;
        (&self.k[layer][start..end], &self.v[layer][start..end])
    }
}
