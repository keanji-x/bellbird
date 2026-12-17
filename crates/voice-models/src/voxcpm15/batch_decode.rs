//! Decode ready segments during gaps in the front segment. Only the ordered
//! consumer runs trimming, speed adjustment and conversion to caller PCM.
use super::{BatchPatchEvent, CancelToken, TtsError};
use std::collections::{BTreeMap, VecDeque};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::Duration;

#[derive(Default)]
struct Pending {
    patches: VecDeque<Vec<f32>>,
    pcm: VecDeque<Vec<f32>>,
    slot: Option<usize>,
    ended: bool,
}

/// Stop draining at the front end marker so a slow sink bounds queued latents
/// to the current window plus the fixed channel capacity, even for long books.
pub(super) fn run(
    rx: Receiver<BatchPatchEvent>,
    count: usize,
    cancel: &CancelToken,
    ahead_limit: usize,
    mut decode: impl FnMut(usize, bool, &[f32], usize) -> Result<Vec<f32>, TtsError>,
    mut deliver: impl FnMut(usize, Option<&[f32]>) -> Result<(), TtsError>,
) -> Result<(), TtsError> {
    let mut queue = BTreeMap::<usize, Pending>::new();
    let mut free = vec![3, 2, 1, 0];
    let mut front = 0;
    let mut ahead = 0;
    let mut first = true;
    let mut batch = Vec::new();
    let mut received = None;

    while front < count {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        while !queue
            .get(&front)
            .is_some_and(|s| s.ended || s.patches.len() >= 4)
        {
            let Some(event) = received.take().or_else(|| rx.try_recv().ok()) else {
                break;
            };
            let id = event.index();
            if id < front || id >= count || id - front >= super::scheduler::MAX_WINDOW {
                return Err(TtsError::Internal("invalid batch segment index".into()));
            }
            let state = queue.entry(id).or_default();
            if state.ended {
                return Err(TtsError::Internal("patch after segment end".into()));
            }
            match event {
                BatchPatchEvent::Patch { patch, .. } => state.patches.push_back(patch),
                BatchPatchEvent::SentenceEnd { .. } => state.ended = true,
            }
        }
        if let Some(state) = queue.get_mut(&front) {
            if let Some(pcm) = state.pcm.pop_front() {
                ahead -= pcm.len();
                deliver(front, Some(&pcm))?;
                continue;
            }
            if state.ended && state.patches.is_empty() {
                deliver(front, None)?;
                if let Some(slot) = state.slot {
                    free.push(slot);
                }
                queue.remove(&front);
                front += 1;
                continue;
            }
        }

        // At most four histories. A sequential stream keeps using one decoder.
        let Some((&id, state)) = queue.range_mut(front..front + 4).find(|(id, state)| {
            !state.patches.is_empty() && (**id == front || ahead < ahead_limit)
        }) else {
            match rx.recv_timeout(Duration::from_millis(50)) {
                Ok(event) => received = Some(event),
                Err(RecvTimeoutError::Timeout) => (),
                Err(RecvTimeoutError::Disconnected) if cancel.is_cancelled() => {
                    return Err(TtsError::Cancelled)
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(TtsError::Internal("missing batch end".into()))
                }
            }
            continue;
        };
        let limit = if first {
            1
        } else if id == front {
            4
        } else {
            2
        };
        let n = limit.min(state.patches.len());
        batch.clear();
        for patch in state.patches.drain(..n) {
            batch.extend_from_slice(&patch);
        }
        let start = state.slot.is_none();
        let slot = match state.slot {
            Some(slot) => slot,
            None => free
                .pop()
                .ok_or_else(|| TtsError::Internal("no free decoder".into()))?,
        };
        state.slot = Some(slot);
        let pcm = decode(slot, start, &batch, n)?;
        if id == front {
            deliver(id, Some(&pcm))?;
            first = false;
        } else {
            ahead += pcm.len();
            state.pcm.push_back(pcm);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    fn patch(id: usize, value: f32) -> BatchPatchEvent {
        BatchPatchEvent::Patch {
            sentence_idx: id,
            patch: vec![value],
        }
    }

    fn end(id: usize) -> BatchPatchEvent {
        BatchPatchEvent::SentenceEnd { sentence_idx: id }
    }

    #[test]
    fn long_requests_preserve_histories_and_empty_boundaries() {
        for count in [1, 4, 8, 9, 32, 33, 58, 256] {
            let (tx, rx) = mpsc::channel::<BatchPatchEvent>();
            for start in (0..count).step_by(8) {
                for id in (start..count.min(start + 8)).rev() {
                    if id % 5 != 1 {
                        tx.send(patch(id, id as f32)).unwrap();
                        tx.send(patch(id, 1.)).unwrap();
                    }
                    tx.send(end(id)).unwrap();
                }
            }
            drop(tx);
            let mut sums = [0.; 4];
            let mut output = vec![Vec::new(); count];
            let mut owner = 0;
            run(
                rx,
                count,
                &CancelToken::new(),
                8,
                |slot, start, input, n| {
                    assert_eq!(n, input.len());
                    if start {
                        sums[slot] = 0.;
                    }
                    Ok(input
                        .iter()
                        .map(|v| {
                            sums[slot] += v;
                            sums[slot]
                        })
                        .collect())
                },
                |id, samples| {
                    assert_eq!(owner, id);
                    if let Some(data) = samples {
                        output[id].extend_from_slice(data);
                    } else {
                        owner += 1;
                    }
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(owner, count);
            for (id, data) in output.iter().enumerate() {
                if id % 5 == 1 {
                    assert!(data.is_empty());
                } else {
                    assert_eq!(data, &[id as f32, id as f32 + 1.]);
                }
            }
        }
    }

    #[test]
    fn idle_decoder_works_ahead_but_respects_budget_and_order() {
        let (tx, rx) = mpsc::channel::<BatchPatchEvent>();
        tx.send(patch(1, 2.)).unwrap();
        tx.send(patch(2, 3.)).unwrap();
        let mut order = Vec::new();
        let mut output = Vec::new();
        run(
            rx,
            3,
            &CancelToken::new(),
            1,
            |_, _, data, _| {
                order.push(data[0]);
                if order.len() == 1 {
                    tx.send(patch(0, 1.)).unwrap();
                    for id in 0..3 {
                        tx.send(end(id)).unwrap();
                    }
                }
                Ok(data.to_vec())
            },
            |_, data| {
                if let Some(samples) = data {
                    output.extend_from_slice(samples);
                }
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(order, [2., 1., 3.]);
        assert_eq!(output, [1., 2., 3.]);
    }

    #[test]
    fn cancellation_disconnect_and_decoder_failure_are_not_eof() {
        let (tx, rx) = mpsc::channel::<BatchPatchEvent>();
        let stop = CancelToken::new();
        stop.cancel();
        assert!(matches!(
            run(
                rx,
                1,
                &stop,
                0,
                |_, _, _, _| unreachable!(),
                |_, _| unreachable!()
            ),
            Err(TtsError::Cancelled)
        ));
        drop(tx);
        for events in [vec![], vec![patch(8, 1.)], vec![end(1), end(1)]] {
            let (tx, rx) = mpsc::channel::<BatchPatchEvent>();
            for event in events {
                tx.send(event).unwrap();
            }
            drop(tx);
            assert!(matches!(
                run(
                    rx,
                    9,
                    &CancelToken::new(),
                    1,
                    |_, _, _, _| unreachable!(),
                    |_, _| unreachable!()
                ),
                Err(TtsError::Internal(_))
            ));
        }
        let (tx, rx) = mpsc::channel::<BatchPatchEvent>();
        tx.send(patch(0, 1.)).unwrap();
        let err = TtsError::Internal("decode failed".into());
        assert_eq!(
            run(
                rx,
                1,
                &CancelToken::new(),
                0,
                |_, _, _, _| Err(err.clone()),
                |_, _| unreachable!()
            ),
            Err(err)
        );
    }

    #[test]
    fn one_slot_channel_slow_reader_and_injected_decoder() {
        let (tx, rx) = mpsc::sync_channel(1);
        let producer = std::thread::spawn(move || {
            for base in (0..64).step_by(8) {
                for i in base..base + 8 {
                    tx.send(patch(i, i as f32)).unwrap();
                }
                for i in (base..base + 8).rev() {
                    tx.send(end(i)).unwrap();
                }
            }
        });
        let mut next = 0;
        run(
            rx,
            64,
            &CancelToken::new(),
            0,
            |slot, start, data, _| {
                assert_eq!(slot, 0);
                assert!(start);
                Ok(data.to_vec())
            },
            |id, data| {
                assert_eq!(id, next);
                if let Some(samples) = data {
                    assert_eq!(samples, &[id as f32]);
                    std::thread::yield_now();
                } else {
                    next += 1;
                }
                Ok(())
            },
        )
        .unwrap();
        producer.join().unwrap();
        assert_eq!(next, 64);
    }

    #[test]
    fn cancel_wakes_an_idle_receiver_with_a_live_sender() {
        let (_tx, rx) = mpsc::channel();
        let cancel = CancelToken::new();
        let worker = cancel.clone();
        let waiter = std::thread::spawn(move || {
            run(
                rx,
                1,
                &worker,
                1,
                |_, _, _, _| unreachable!(),
                |_, _| unreachable!(),
            )
        });
        cancel.cancel();
        assert_eq!(waiter.join().unwrap(), Err(TtsError::Cancelled));
    }
}
