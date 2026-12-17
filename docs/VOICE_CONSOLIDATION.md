# VoxCPM2 playback consolidation

The public C stream still emits 24 kHz mono PCM16. Pass the delivered rate to
the queue and alignment collector, even when the decoder runs at a different
rate. A 10 ms hop contains 240, 441 or 480 samples at 24, 44.1 or 48 kHz.
Partial hops retain their exact final frame offset. Unsupported hop sizes
disable optional alignment. The audio stream remains available.

## Android output contract

The JNI initializer uses the model bound to the process, whether it came
from a path or an APK file descriptor. A second initializer cannot switch
the process between public C and native output modes. System TTS, preview,
the self-check WAV and batch playback use the same mono PCM16 rate.

For AIDL v2, wait for `getEngineInfoJson().ok` before opening a track.
The cold snapshot omits `sampleRate`. An early open closes the supplied
pipe and reports `ERR_ENGINE_NOT_READY`. Retry with a new pipe once ready.
An optional integer `expectedSampleRate` mismatch is an invalid request.
Use `onSessionStarted` to verify the rate before consuming audio. Reconnect
and refresh metadata after an engine or model pack replacement.

## Review order

1. Check timing independently of synthesis. Run `cargo test -p voice-align`
   and `cargo test -p voice-models runtime::`. Verify startup, capacity,
   low-watermark release and sample offsets with the same durations.
2. Switch output only when the engine, JNI, Android TTS, preview, batch
   metadata and reader clocks agree. Test cold metadata lookup, model pack
   replacement, playback speed, cancellation and reconnect. Keep the public
   C contract isolated from Android-specific changes.
3. Compare the existing fixed batches with bounded four-slot refill and
   ordered delivery. Record actual lane occupancy, first playable audio,
   stalls, memory and energy per equal text. Check short and long requests,
   including the 32/33 item boundary. Verify that changing scheduler order
   preserves item ownership and uses independent decoder histories.
4. Evaluate auxiliary diffusion graphs separately. Include cold preparation
   and size in the decision. Retain the normal graph while preparing.

## Evidence and limits

The Xiaomi 15 prototype combined changes from several stages. Its reader
opened a 48 kHz track without observed underruns. Occasional changes in
voice, timing and clarity were still reported. Replay paired passages at
fixed voice, speed and per-item seed, and listen to the worst segments in
context. Count anomalies per 100 sentences separately from audio underruns.

The nine-item prototype saved 10.33% in one scheduling comparison. A
two-lane graph saved 44.03% locally but only 0.26% over an eighteen-item
run. These results have different baselines. Neither measures battery
savings. Keep GPU decoding, wider queues, reduced diffusion steps and
stop-threshold changes out of this series.

## Native output check

Run `voice-cli stream-sim --qtts <model.qtts> --native-rate --out native.wav`
and repeat without `--native-rate` for the public-format baseline. Compare
the reported `output_hz` with the WAV header and compute duration from
sample frames divided by that rate. The simulated pull size is 200 ms
in either mode. No Android playback or energy measurement is implied.

VoxCPM selects the decoder rate before opening streams. A matching rate
borrows each decoder chunk without filtering or allocating a second copy.
Silence trimming, speed adjustment and PCM16 conversion still run. Qwen
already outputs 24 kHz. Public C clients continue to receive 24 kHz.

## Bounded refill candidate

The four physical LM slots retain their own KV positions. Only a live
Full-NPU B4 stream with sufficient reported playback time may replace a
finished lane. A replacement can be at most seven segments ahead of the
oldest active segment. Its noise seed, stop counter and onset steps belong
to the segment. Adjacent rows with different step counts run separately on
the existing graphs. No auxiliary graphs are required.

A single AudioVAE worker favors the first unplayed segment. During gaps it
can decode up to three later segments, each with independent causal history.
At eight seconds of queued native samples it stops speculative decoding
(the last call can add up to two patches). A custom decoder factory uses
one session. Only in-order audio enters the output DSP. Subsegments reset
decoder and DSP state; only the last one closes its original item.

For validation, compare the same Core before and after this change with
one unchanged v4 pack. Use both nine and eighteen items, then 58 items
with mixed lengths, empty items and split inputs. Test slow reads, stop
and restart. With profiling enabled, compare the wave's initial width,
segment range, rounds and full rounds. Do not infer B4 utilization from
graph loading. Check per-item boundaries, first audio, playback gaps, peak
memory and unexpected speech before using elapsed time to decide on rollout.
