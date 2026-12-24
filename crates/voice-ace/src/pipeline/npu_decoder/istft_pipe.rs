//! Bounded async job queue, spectrum buffer pool, and inline fallback for
//! [`StreamingStereoIstft`].

use std::{sync::mpsc, time::Duration};
use voice_contract::{CancelToken, TtsError};
use crate::audio::StreamingStereoIstft;
use super::NpuAceDecoder;

pub(super) struct IstftJob {
    pub(super) spec: Vec<f32>,
    pub(super) valid_t: usize,
    pub(super) is_final: bool,
}

/// Bounded queue depth between `dec_tail` and the async iSTFT worker.
pub(super) const ISTFT_JOB_QUEUE_CAP: usize = 2;

/// Exact peak live `spec_chunk` buffers in the async pipeline:
/// 1 active in the iSTFT worker + `ISTFT_JOB_QUEUE_CAP` (2) queued + 1 active/recycling in producer = 4.
pub(super) const SPEC_POOL_SLOTS: usize = ISTFT_JOB_QUEUE_CAP + 2;

impl NpuAceDecoder {
    pub(super) fn emit_pcm_chunk(
        skip_ref: &mut usize,
        emitted_ref: &mut usize,
        cancel: &CancelToken,
        item: Result<Vec<f32>, TtsError>,
        on_pcm_chunk: &mut dyn FnMut(&[f32]),
    ) -> Result<(), TtsError> {
        let pcm = item?;
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        let slice = if *skip_ref >= pcm.len() {
            *skip_ref -= pcm.len();
            return Ok(());
        } else if *skip_ref > 0 {
            let s = &pcm[*skip_ref..];
            *skip_ref = 0;
            s
        } else {
            pcm.as_slice()
        };
        if !slice.is_empty() {
            *emitted_ref += slice.len();
            on_pcm_chunk(slice);
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
        }
        Ok(())
    }

    pub(super) fn drain_ready_istft(
        pcm_rx: &mpsc::Receiver<Result<Vec<f32>, TtsError>>,
        skip_ref: &mut usize,
        emitted_ref: &mut usize,
        cancel: &CancelToken,
        on_pcm_chunk: &mut dyn FnMut(&[f32]),
    ) -> Result<(), TtsError> {
        while let Ok(item) = pcm_rx.try_recv() {
            Self::emit_pcm_chunk(skip_ref, emitted_ref, cancel, item, on_pcm_chunk)?;
        }
        Ok(())
    }

    pub(super) fn drain_recycled_specs(
        recycle_rx: &mpsc::Receiver<Vec<f32>>,
        spec_pool: &mut Vec<Vec<f32>>,
    ) {
        while let Ok(buf) = recycle_rx.try_recv() {
            if spec_pool.len() < SPEC_POOL_SLOTS {
                spec_pool.push(buf);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn submit_istft_job(
        mut pending: Option<IstftJob>,
        job_tx: Option<&mpsc::SyncSender<IstftJob>>,
        pcm_rx: Option<&mpsc::Receiver<Result<Vec<f32>, TtsError>>>,
        recycle_rx: Option<&mpsc::Receiver<Vec<f32>>>,
        inline_istft: Option<&mut StreamingStereoIstft>,
        spec_pool: &mut Vec<Vec<f32>>,
        skip_ref: &mut usize,
        emitted_ref: &mut usize,
        cancel: &CancelToken,
        on_pcm_chunk: &mut dyn FnMut(&[f32]),
    ) -> Result<(), TtsError> {
        if let Some(istft) = inline_istft {
            let Some(job) = pending.take() else {
                return Ok(());
            };
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            let mut cb_err: Option<TtsError> = None;
            let res = istft.push_stft_frames(&job.spec, job.valid_t, job.is_final, &mut |pcm| {
                if cb_err.is_some() {
                    return;
                }
                if cancel.is_cancelled() {
                    cb_err = Some(TtsError::Cancelled);
                    return;
                }
                let slice = if *skip_ref >= pcm.len() {
                    *skip_ref -= pcm.len();
                    return;
                } else if *skip_ref > 0 {
                    let s = &pcm[*skip_ref..];
                    *skip_ref = 0;
                    s
                } else {
                    pcm
                };
                if !slice.is_empty() {
                    *emitted_ref += slice.len();
                    on_pcm_chunk(slice);
                    if cancel.is_cancelled() {
                        cb_err = Some(TtsError::Cancelled);
                    }
                }
            });
            if spec_pool.len() < SPEC_POOL_SLOTS {
                spec_pool.push(job.spec);
            }
            if let Some(err) = cb_err {
                return Err(err);
            }
            res?;
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            return Ok(());
        }

        let job_tx = job_tx.expect("async job_tx present");
        let pcm_rx = pcm_rx.expect("async pcm_rx present");
        let recycle_rx = recycle_rx.expect("async recycle_rx present");
        while let Some(job) = pending.take() {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            Self::drain_recycled_specs(recycle_rx, spec_pool);
            Self::drain_ready_istft(pcm_rx, skip_ref, emitted_ref, cancel, on_pcm_chunk)?;
            match job_tx.try_send(job) {
                Ok(()) => break,
                Err(mpsc::TrySendError::Full(returned)) => {
                    pending = Some(returned);
                    match pcm_rx.recv_timeout(Duration::from_millis(2)) {
                        Ok(item) => {
                            Self::emit_pcm_chunk(skip_ref, emitted_ref, cancel, item, on_pcm_chunk)?
                        }
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                        Err(mpsc::RecvTimeoutError::Disconnected) => {
                            return Err(if cancel.is_cancelled() {
                                TtsError::Cancelled
                            } else {
                                TtsError::Internal("iSTFT worker thread disconnected".into())
                            });
                        }
                    }
                }
                Err(mpsc::TrySendError::Disconnected(_)) => {
                    Self::drain_ready_istft(pcm_rx, skip_ref, emitted_ref, cancel, on_pcm_chunk)?;
                    return Err(if cancel.is_cancelled() {
                        TtsError::Cancelled
                    } else {
                        TtsError::Internal("iSTFT worker thread disconnected".into())
                    });
                }
            }
        }
        Ok(())
    }
}
