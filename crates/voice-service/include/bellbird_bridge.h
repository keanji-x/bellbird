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
#define BELLBIRD_FLIGHT_WIRE_LEN        13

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
int64_t bellbird_install_breadcrumb_with_boot_id(int32_t fd, uint64_t boot_id);
#endif
size_t bellbird_flight_recorder(int32_t previous, int64_t* output, size_t capacity);
uint8_t bellbird_model_family(void);
size_t bellbird_active_accel_info(int32_t* out, size_t capacity);

/* System 1 prosody control & validation (ffi/prosody.rs) */
VoiceStatus bellbird_prosody_set_config(uint8_t mode, uint8_t intensity);
VoiceStatus bellbird_prosody_load_path(const char* model_path);
VoiceStatus bellbird_prosody_load_fd(
    int32_t fd,
    uint64_t offset,
    uint64_t len,
    const char* label
);
VoiceStatus bellbird_prosody_unload(void);
char* bellbird_prosody_status_json(void);
char* bellbird_prosody_inspect_json(const char* model_path);
char* bellbird_prosody_validate_file_json(const char* model_path);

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

uint8_t bellbird_model_modality(void);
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
void bellbird_music_stream_free(BellbirdMusicStreamHandle* handle);

#ifdef __cplusplus
}
#endif

#endif /* BELLBIRD_BRIDGE_H */
