//! Attention primitives: Layer-0 GQA/dot/AXPY re-exports and parallel single-token GQA.

pub use voice_hal::neon_attn::{
    axpy_128_bf16, axpy_128_f32, dot_128_bf16, dot_128_f32, gqa_attend_single,
};

/// Parallel single-token GQA. Partition queries only, preserving the scalar
/// accumulation order for each head and sharing the existing CPU pool.
/// Each worker owns a bounded stack buffer sized to the model context.
pub fn gqa_parallel<const CAP: usize>(
    pool: &voice_hal::ClusterThreadPool,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    len: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    assert!(len > 0 && len <= CAP && head_dim > 0);
    assert_eq!(q.len(), out.len());
    assert!(q.len().is_multiple_of(head_dim));
    assert_eq!(k.len(), v.len());
    assert!(k.len().is_multiple_of(len));
    let stride = k.len() / len;
    assert!(stride > 0 && stride.is_multiple_of(head_dim) && q.len().is_multiple_of(stride));
    let group_size = q.len() / stride;
    let scale = 1.0 / (head_dim as f32).sqrt();
    pool.parallel_chunks_mut(out, head_dim, |first, heads| {
        let mut scores = [0.; CAP];
        for (i, dst) in heads.chunks_exact_mut(head_dim).enumerate() {
            let head = first + i;
            let offset = (head / group_size) * head_dim;
            gqa_attend_single(
                &q[head * head_dim..][..head_dim],
                &k[offset..],
                &v[offset..],
                len,
                1,
                1,
                head_dim,
                stride,
                scale,
                &mut scores,
                dst,
            );
        }
    });
}

#[test]
fn grouped_parallel_matches_serial_across_uneven_partitions() {
    use voice_hal::{ClusterRole, ClusterThreadPool};
    let pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, vec![0, 1, 2, 3]);
    let values = |n| (0..n).map(|i| (i as f32 * 0.03).sin()).collect::<Vec<_>>();
    let (q, k, v) = (values(896), values(128 * 17), values(128 * 17));
    let mut expected = [0.; 896];
    let mut actual = [0.; 896];
    gqa_attend_single(
        &q,
        &k,
        &v,
        17,
        14,
        7,
        64,
        128,
        0.125,
        &mut [0.; 17],
        &mut expected,
    );
    gqa_parallel::<32>(&pool, &q, &k, &v, 17, 64, &mut actual);
    assert_eq!(actual, expected);
}
