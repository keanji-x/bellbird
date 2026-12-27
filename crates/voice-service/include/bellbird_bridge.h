#ifndef BELLBIRD_BRIDGE_H
#define BELLBIRD_BRIDGE_H

#include <stddef.h>
#include <stdint.h>
#include "voice_engine.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Private companion C-ABI to the frozen crates/voice-contract/include/voice_engine.h.
 * Linked exclusively with the matching libvoice_engine.so build. */

#define BELLBIRD_MAX_BATCH_SENTENCES    256
#define BELLBIRD_MAX_BATCH_TOTAL_BYTES  (256u * 1024u)
#define BELLBIRD_MAX_ANCHOR_WAV_BYTES   1310720u
#define BELLBIRD_ALIGNMENT_WORD_DSP     1
#define BELLBIRD_MAX_ALIGNMENT_INTS     (384 * 3)
#define BELLBIRD_MAX_ALIGNMENT_OWNERS   BELLBIRD_MAX_BATCH_SENTENCES
#define BELLBIRD_MAX_OBSERVATION_LEN    1024

typedef struct VoiceBatchStreamHandle VoiceBatchStreamHandle;

typedef struct BellbirdBatchChunkMeta {
    uint32_t bytes_written;
    uint32_t sentence_index;
    uint8_t  sentence_done;
    uint8_t  is_final;
} BellbirdBatchChunkMeta;

/* Initialization & output format (ffi/mod.rs) */
VoiceStatus bellbird_init_native(
    const char* path,
    int32_t fd,
    uint64_t offset,
    uint64_t len,
    const char* cache
);
uint32_t bellbird_output_sample_rate(void);
VoiceStatus bellbird_reset_engine(void);

/* Streaming, batch synthesis, alignment & audiobook buffering (ffi/stream.rs) */
VoiceStatus bellbird_synthesize_stream_with_control(
    const char* text,
    const char* voice_id,
    float speech_rate,
    const char* control_prompt,
    const VoiceCancelToken* cancel_token,
    VoiceStreamHandle** out_handle
);
VoiceStatus bellbird_synthesize_stream_with_intent(
    const char* text,
    const char* voice_id,
    float speech_rate,
    uint8_t intent_mode,
    const char* control_prompt,
    const VoiceCancelToken* cancel_token,
    VoiceStreamHandle** out_handle
);
VoiceStatus bellbird_synthesize_batch_stream(
    const char* const* sentences,
    size_t sentence_count,
    const char* voice_id,
    float speech_rate,
    const char* control_prompt,
    const VoiceCancelToken* cancel_token,
    VoiceBatchStreamHandle** out_handle
);
void bellbird_batch_report_runway(VoiceBatchStreamHandle* handle, double seconds);
VoiceStatus bellbird_batch_read_pcm_into(
    VoiceBatchStreamHandle* handle,
    uint8_t* out_buf,
    size_t out_buf_len,
    BellbirdBatchChunkMeta* out_meta
);
void bellbird_batch_stream_free(VoiceBatchStreamHandle* handle);
VoiceStatus bellbird_stream_enable_audiobook(VoiceStreamHandle* handle);
VoiceStatus bellbird_stream_enable_alignment(
    VoiceStreamHandle* handle,
    const char* raw_text_utf8,
    uint32_t leading_trim_utf16,
    uint8_t mode
);
VoiceStatus bellbird_batch_stream_enable_alignment(
    VoiceBatchStreamHandle* handle,
    const char* const* raw_texts_utf8,
    const uint32_t* leading_trims_utf16,
    size_t count,
    uint8_t mode
);
int32_t bellbird_stream_take_alignment_tokens(
    VoiceStreamHandle* handle,
    int32_t* out,
    size_t cap
);
int32_t bellbird_batch_stream_take_alignment_tokens(
    VoiceBatchStreamHandle* handle,
    uint32_t local_idx,
    int32_t* out,
    size_t cap
);

/* Style presets, custom voices & anchor WAV import/export (ffi/voices.rs) */
char* bellbird_list_supported_languages_json(void);
char* bellbird_list_style_presets_json(void);
uint8_t bellbird_supports_style_control(void);
VoiceStatus bellbird_set_voices_dir(const char* voices_dir);
uint8_t bellbird_supports_voice_cloning(void);
char* bellbird_list_custom_voices_json(void);
VoiceStatus bellbird_create_voice_from_pcm(
    const char* display_name,
    const int16_t* pcm_samples,
    size_t sample_count,
    uint32_t sample_rate,
    const char* language_tag,
    const VoiceCancelToken* cancel_token,
    char** out_voice_json
);
VoiceStatus bellbird_create_voice_from_style(
    const char* display_name,
    const char* control_prompt,
    const char* language_tag,
    const VoiceCancelToken* cancel_token,
    char** out_voice_json
);
VoiceStatus bellbird_delete_custom_voice(const char* voice_id);
VoiceStatus bellbird_rename_custom_voice(
    const char* voice_id,
    const char* display_name,
    char** out_voice_json
);
VoiceStatus bellbird_import_anchor_wav(
    const uint8_t* wav_bytes,
    size_t wav_len,
    const char* display_name,
    const VoiceCancelToken* cancel_token,
    char** out_voice_json
);
VoiceStatus bellbird_export_anchor_wav(
    const char* voice_id,
    uint8_t include_transcript,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_len
);

/* Diagnostics, self-check, observation & breadcrumb (ffi/diagnostics.rs) */
uint8_t bellbird_is_htp_active(void);
uint8_t bellbird_supports_batch4(void);
VoiceStreamHandle* bellbird_open_self_check(void);
size_t bellbird_observation(const VoiceStreamHandle* handle, double* output, size_t capacity);
#if defined(__unix__) || defined(__APPLE__)
int64_t bellbird_install_breadcrumb(int32_t fd);
#endif
uint8_t bellbird_model_family(void);
size_t bellbird_active_accel_info(int32_t* out, size_t capacity);
void bellbird_perf_capture_set(uint8_t enabled);
uint8_t bellbird_perf_enabled_v1(void);
/* Requires a NUL-terminated UTF-8 ASCII key=value string (<= 512 bytes). */
uint8_t bellbird_perf_emit_v1(const char* line);
/* Writes whole-line UTF-8 bytes separated by '\n' without a NUL terminator. */
size_t bellbird_perf_drain(uint8_t* out_buf, size_t out_cap);

/* Music modality & streaming generation (ffi/music.rs) */
#define BELLBIRD_MODALITY_UNKNOWN  0u
#define BELLBIRD_MODALITY_TTS      1u
#define BELLBIRD_MODALITY_MUSIC    2u

#define BELLBIRD_MUSIC_STAGE_ENCODING_TEXT  0u
#define BELLBIRD_MUSIC_STAGE_COMPOSING_LM   1u
#define BELLBIRD_MUSIC_STAGE_RENDERING_FLOW 2u
#define BELLBIRD_MUSIC_STAGE_DECODING_AUDIO 3u
#define BELLBIRD_MUSIC_STAGE_DONE           4u

#define BELLBIRD_MUSIC_FLAG_NPU_RELEASED    1u
#define BELLBIRD_MUSIC_FLAG_DECODER_256     2u
#define BELLBIRD_MUSIC_FLAG_LYRIC_ALIGNMENT_READY 4u

typedef struct BellbirdMusicStreamHandle BellbirdMusicStreamHandle;

typedef struct BellbirdMusicProgress {
    uint8_t  stage;
    uint8_t  flags;
    uint8_t  _pad[2];
    uint32_t current;
    uint32_t total;
    uint32_t _pad2;
    uint64_t emitted_samples;
} BellbirdMusicProgress;

typedef struct BellbirdPcmHealth {
    uint64_t frame_count;
    uint64_t clip_count;
    uint64_t hard_jump_count;
    double   rms_db;
    uint32_t peak_abs;
    uint8_t  is_silent;
    uint8_t  is_clipped;
    uint8_t  is_healthy;
    uint8_t  _pad;
} BellbirdPcmHealth;

typedef struct BellbirdMusicRenderResult {
    uint64_t          pcm_bytes_written;
    uint32_t          sample_rate;
    uint32_t          duration_ms;
    BellbirdPcmHealth health;
} BellbirdMusicRenderResult;

typedef void (*BellbirdMusicProgressFn)(
    const BellbirdMusicProgress* progress,
    void* user_data
);

uint8_t bellbird_model_modality(void);
char* bellbird_music_capabilities_json(void);
uint32_t bellbird_music_recommended_duration_ms(void);
uint32_t bellbird_music_resolve_duration_ms(const char* request_json);
VoiceStatus bellbird_music_open_stream(
    const char* request_json,
    const VoiceCancelToken* cancel_token,
    BellbirdMusicStreamHandle** out_handle
);
VoiceStatus bellbird_music_open_self_check(
    const VoiceCancelToken* cancel_token,
    BellbirdMusicStreamHandle** out_handle
);
VoiceStatus bellbird_music_read_pcm_into(
    BellbirdMusicStreamHandle* handle,
    uint8_t* out_buf,
    size_t out_buf_len,
    VoiceChunkMeta* out_meta
);
VoiceStatus bellbird_music_get_progress(
    const BellbirdMusicStreamHandle* handle,
    BellbirdMusicProgress* out_progress
);
char* bellbird_music_stream_lyric_alignment_json(
    const BellbirdMusicStreamHandle* handle
);
void bellbird_music_stream_free(BellbirdMusicStreamHandle* handle);

VoiceStatus bellbird_music_render_to_wav(
    const char* request_json,
    const char* out_wav_path,
    const VoiceCancelToken* cancel_token,
    BellbirdMusicProgressFn progress_cb,
    void* progress_user_data,
    BellbirdMusicRenderResult* out_result
);

/* Zero-dependency stereo PCM16 LE music DSP & WAV helpers (backed by voice-dsp::music_dsp) */
VoiceStatus bellbird_music_dsp_crossfade_pcm16(
    const uint8_t* tail_a,
    size_t tail_a_len,
    const uint8_t* head_b,
    size_t head_b_len,
    uint32_t max_frames,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_len
);
VoiceStatus bellbird_music_dsp_fade_in_pcm16(
    uint8_t* pcm,
    size_t pcm_len,
    uint32_t start_frame,
    uint32_t total_fade_frames
);
VoiceStatus bellbird_music_dsp_fade_out_pcm16(
    uint8_t* pcm,
    size_t pcm_len,
    uint32_t fade_frames
);
VoiceStatus bellbird_music_dsp_check_pcm_health(
    const uint8_t* pcm,
    size_t pcm_len,
    BellbirdPcmHealth* out_health
);
VoiceStatus bellbird_music_write_wav_atomic(
    const char* out_wav_path,
    const uint8_t* pcm,
    size_t pcm_len,
    uint32_t sample_rate
);

#ifdef __cplusplus
}
#endif

#endif /* BELLBIRD_BRIDGE_H */
