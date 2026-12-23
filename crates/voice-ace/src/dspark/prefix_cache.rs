//! Resident DSpark LM prefix prefill snapshot cache key, storage, and shape validation.

use crate::{
    assets::AceAssets,
    config::{AceConfig, LM_WIDTH},
    dspark::{
        flash::DSPARK_TAP_TOTAL_DIM, DSPARK_GDN_HEAD_DIM, DSPARK_GDN_ROWS_PER_SHARD,
    },
};

const GDN_SHARD_ELEMS: usize = DSPARK_GDN_ROWS_PER_SHARD * DSPARK_GDN_HEAD_DIM;

/// Complete lossless cache key for a resident DSpark LM prefix prefill snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixPrefillKey {
    pub prefix_ids: Vec<u32>,
    pub loop_depth: usize,
    pub capacity: usize,
    pub model_fp: Option<[u8; 16]>,
    pub assets_fp: [u8; 16],
    pub dspark_append_seq: Option<usize>,
}

impl PrefixPrefillKey {
    pub fn from_run(cfg: &AceConfig, assets: &AceAssets, prefix_ids: &[u32]) -> Self {
        Self {
            prefix_ids: prefix_ids.to_vec(),
            loop_depth: cfg.loop_depth,
            capacity: cfg.capacity,
            model_fp: cfg.model_fp,
            assets_fp: assets.model_fp(),
            dspark_append_seq: cfg.dspark.as_ref().and_then(|d| d.append_seq),
        }
    }
}

/// Cached post-prefill state tied strictly to a single live resident LM `Flash` instance.
///
/// Storing `prefix_taps` lets cache hits replay `dspark_draft`'s append-only KV bank from
/// `pos = 0` with zero plugin changes, while `music0..5` reuse their resident KV prefix
/// `[0..prefix_len)` and reset GDN state via `gdn_override = Some(&prev_gdn[step_idx])` at
/// `pos = prefix_len`.
pub struct PrefixPrefillCache {
    pub flash_instance_id: u64,
    pub key: PrefixPrefillKey,
    pub last_hidden: Vec<f32>,
    pub prev_gdn: Vec<Vec<f32>>,
    pub prefix_taps: Vec<f32>,
}

impl PrefixPrefillCache {
    pub fn matches(&self, key: &PrefixPrefillKey) -> bool {
        &self.key == key
    }

    pub fn matches_for_flash(&self, flash_instance_id: u64, key: &PrefixPrefillKey) -> bool {
        self.flash_instance_id == flash_instance_id && self.matches(key)
    }

    pub fn byte_len(&self) -> usize {
        let gdn: usize = self.prev_gdn.iter().map(|v| v.len()).sum();
        (self.last_hidden.len() + gdn + self.prefix_taps.len()) * std::mem::size_of::<f32>()
    }
}

/// Verify that a cached prefix snapshot matches the expected tensor shapes and has finite
/// `last_hidden` values before replaying it onto a live `Flash` instance.
pub(crate) fn cache_entry_shape_valid(
    entry: &PrefixPrefillCache,
    prefix_len: usize,
    n_visits: usize,
) -> bool {
    let Some(exp_taps) = prefix_len.checked_mul(DSPARK_TAP_TOTAL_DIM) else {
        return false;
    };
    entry.last_hidden.len() == LM_WIDTH
        && entry.prev_gdn.len() == n_visits
        && entry.prev_gdn.iter().all(|g| g.len() == GDN_SHARD_ELEMS)
        && entry.prefix_taps.len() == exp_taps
        && entry.last_hidden.iter().all(|v| v.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_key() -> PrefixPrefillKey {
        PrefixPrefillKey {
            prefix_ids: vec![1, 2, 3],
            loop_depth: 1,
            capacity: 64,
            model_fp: Some([1; 16]),
            assets_fp: [2; 16],
            dspark_append_seq: Some(1),
        }
    }

    fn valid_entry(prefix_len: usize, n_visits: usize) -> PrefixPrefillCache {
        PrefixPrefillCache {
            flash_instance_id: 42,
            key: sample_key(),
            last_hidden: vec![0.25; LM_WIDTH],
            prev_gdn: vec![vec![0.0; GDN_SHARD_ELEMS]; n_visits],
            prefix_taps: vec![0.0; prefix_len * DSPARK_TAP_TOTAL_DIM],
        }
    }

    #[test]
    fn key_and_flash_matching_rejects_every_mutation() {
        let base_key = sample_key();
        let entry = PrefixPrefillCache {
            flash_instance_id: 42,
            key: base_key.clone(),
            last_hidden: Vec::new(),
            prev_gdn: Vec::new(),
            prefix_taps: Vec::new(),
        };
        assert!(entry.matches(&base_key));
        assert!(entry.matches_for_flash(42, &base_key));
        assert!(!entry.matches_for_flash(43, &base_key));
        for mutated in [
            PrefixPrefillKey { prefix_ids: vec![1, 2, 4], ..base_key.clone() },
            PrefixPrefillKey { loop_depth: 2, ..base_key.clone() },
            PrefixPrefillKey { capacity: 128, ..base_key.clone() },
            PrefixPrefillKey { model_fp: Some([9; 16]), ..base_key.clone() },
            PrefixPrefillKey { model_fp: None, ..base_key.clone() },
            PrefixPrefillKey { assets_fp: [9; 16], ..base_key.clone() },
            PrefixPrefillKey { dspark_append_seq: Some(2), ..base_key.clone() },
            PrefixPrefillKey { dspark_append_seq: None, ..base_key.clone() },
        ] {
            assert!(!entry.matches(&mutated));
            assert!(!entry.matches_for_flash(42, &mutated));
        }
    }

    #[test]
    fn byte_len_counts_all_f32_buffers() {
        let entry = valid_entry(3, 2);
        let expected_elems = LM_WIDTH + 2 * GDN_SHARD_ELEMS + 3 * DSPARK_TAP_TOTAL_DIM;
        assert_eq!(entry.byte_len(), expected_elems * std::mem::size_of::<f32>());
    }

    #[test]
    fn shape_validation_checks_lengths_finiteness_and_overflow() {
        let (prefix_len, n_visits) = (3usize, 2usize);
        let base = valid_entry(prefix_len, n_visits);
        assert!(cache_entry_shape_valid(&base, prefix_len, n_visits));

        let mut bad_hidden_len = valid_entry(prefix_len, n_visits);
        bad_hidden_len.last_hidden.pop();
        assert!(!cache_entry_shape_valid(&bad_hidden_len, prefix_len, n_visits));

        let mut bad_hidden_nan = valid_entry(prefix_len, n_visits);
        bad_hidden_nan.last_hidden[0] = f32::NAN;
        assert!(!cache_entry_shape_valid(&bad_hidden_nan, prefix_len, n_visits));

        let mut bad_hidden_inf = valid_entry(prefix_len, n_visits);
        bad_hidden_inf.last_hidden[LM_WIDTH - 1] = f32::INFINITY;
        assert!(!cache_entry_shape_valid(&bad_hidden_inf, prefix_len, n_visits));

        let mut bad_visit_count = valid_entry(prefix_len, n_visits);
        bad_visit_count.prev_gdn.pop();
        assert!(!cache_entry_shape_valid(&bad_visit_count, prefix_len, n_visits));

        let mut bad_gdn_len = valid_entry(prefix_len, n_visits);
        bad_gdn_len.prev_gdn[1].pop();
        assert!(!cache_entry_shape_valid(&bad_gdn_len, prefix_len, n_visits));

        let mut bad_taps_len = valid_entry(prefix_len, n_visits);
        bad_taps_len.prefix_taps.pop();
        assert!(!cache_entry_shape_valid(&bad_taps_len, prefix_len, n_visits));

        assert!(!cache_entry_shape_valid(&base, usize::MAX, n_visits));
    }
}
