//! Thin `.qtts` container loaders for `voice-nn` atomic primitives, plus re-exports.

use crate::qtts_format::QttsContainer;
use voice_contract::TtsError;
use voice_hal::quant::QuantDType;
use voice_hal::repack::RepackCache;

pub(crate) use voice_nn::{
    BiasedLinear, DepthwiseCausalConv1d, EmbeddingTable, FloatWeightView, LinearWeight,
    Snake1dParams,
};

pub(crate) fn float_weight_from_qtts<'a>(
    container: &'a QttsContainer,
    name: &str,
) -> Result<FloatWeightView<'a>, TtsError> {
    let (entry, bytes) = container
        .tensor_bytes(name)
        .ok_or_else(|| TtsError::InvalidModel(format!("missing float tensor: {name}")))?;
    FloatWeightView::from_raw(
        name,
        entry.dtype,
        bytes,
        [
            entry.shape[0] as usize,
            entry.shape[1] as usize,
            entry.shape[2] as usize,
            entry.shape[3] as usize,
        ],
        entry.ndim as usize,
    )
}

pub(crate) fn linear_weight_from_qtts<'a>(
    container: &'a QttsContainer,
    repack: &'a RepackCache,
    name: &str,
) -> Result<LinearWeight<'a>, TtsError> {
    let (entry, _) = container
        .tensor_bytes(name)
        .ok_or_else(|| TtsError::InvalidModel(format!("missing linear tensor: {name}")))?;
    match entry.dtype {
        QuantDType::Q4_0G32 => {
            let view = repack.get(name).ok_or_else(|| {
                TtsError::InvalidModel(format!(
                    "missing repacked Q4 tensor in RepackCache: {name}"
                ))
            })?;
            if entry.ndim != 2 || entry.shape[..2] != [view.n as u64, view.k as u64] {
                return Err(TtsError::InvalidModel(format!(
                    "repacked dimensions differ for {name}"
                )));
            }
            Ok(LinearWeight::Q4(view))
        }
        QuantDType::Q8_0G32 => Ok(LinearWeight::Q8(container.tensor_q8_view(name)?)),
        other => Err(TtsError::InvalidModel(format!(
            "unsupported linear weight dtype {other:?} for {name}"
        ))),
    }
}

pub(crate) fn biased_linear_from_qtts<'a>(
    container: &'a QttsContainer,
    repack: &'a RepackCache,
    prefix: &str,
) -> Result<BiasedLinear<'a>, TtsError> {
    let weight = linear_weight_from_qtts(container, repack, &format!("{prefix}.weight"))?;
    let bias = container.tensor_f32_vec(&format!("{prefix}.bias"))?;
    BiasedLinear::new(prefix, weight, bias)
}

pub(crate) fn embedding_from_qtts<'a>(
    container: &'a QttsContainer,
    name: &str,
) -> Result<EmbeddingTable<'a>, TtsError> {
    let (entry, bytes) = container
        .tensor_bytes(name)
        .ok_or_else(|| TtsError::InvalidModel(format!("missing embedding tensor: {name}")))?;
    if entry.ndim != 2 {
        return Err(TtsError::InvalidModel(format!(
            "embedding {name} must be 2D, got ndim={}",
            entry.ndim
        )));
    }
    let rows = entry.shape[0] as usize;
    let dim = entry.shape[1] as usize;
    if rows == 0 || dim == 0 {
        return Err(TtsError::InvalidModel(format!(
            "embedding {name} has empty shape [{rows}, {dim}]"
        )));
    }
    match entry.dtype {
        QuantDType::F16 => EmbeddingTable::from_f16_bytes(name, rows, dim, bytes),
        QuantDType::Q8_0G32 => Ok(EmbeddingTable::from_q8(container.tensor_q8_view(name)?)),
        other => Err(TtsError::InvalidModel(format!(
            "unsupported embedding dtype {other:?} for {name}"
        ))),
    }
}

pub(crate) fn snake1d_from_qtts(
    container: &QttsContainer,
    name: &str,
) -> Result<Snake1dParams, TtsError> {
    let alpha = container.tensor_f32_vec(name)?;
    Ok(Snake1dParams::from_alpha_default(alpha))
}

pub(crate) fn depthwise_conv_from_qtts(
    container: &QttsContainer,
    prefix: &str,
    dilation: usize,
) -> Result<DepthwiseCausalConv1d, TtsError> {
    let w = float_weight_from_qtts(container, &format!("{prefix}.weight"))?;
    let bias = container.tensor_f32_vec(&format!("{prefix}.bias"))?;
    let bias_len = bias.len();
    DepthwiseCausalConv1d::from_weight_view(w, bias, dilation).map_err(|_| {
        TtsError::InvalidModel(format!(
            "invalid depthwise conv at {prefix}: shape={:?} bias={bias_len}",
            w.shape
        ))
    })
}
