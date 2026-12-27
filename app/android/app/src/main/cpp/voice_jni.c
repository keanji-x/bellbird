#include <jni.h>
#include <limits.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include "voice_engine.h"
#include "bellbird_bridge.h"

static int jni_clear_if_exception(JNIEnv* env) {
    if ((*env)->ExceptionCheck(env)) {
        (*env)->ExceptionClear(env);
        return 1;
    }
    return 0;
}

static int write_status(JNIEnv* env, jintArray j_out_status, VoiceStatus st) {
    if (jni_clear_if_exception(env)) {
        return 0;
    }
    if (!j_out_status) {
        return 1;
    }
    jsize len = (*env)->GetArrayLength(env, j_out_status);
    if (jni_clear_if_exception(env) || len < 1) {
        return 0;
    }
    jint v = (jint)st;
    (*env)->SetIntArrayRegion(env, j_out_status, 0, 1, &v);
    if (jni_clear_if_exception(env)) {
        return 0;
    }
    return 1;
}

static int is_buffer_readonly(JNIEnv* env, jobject buf);

// Convert standard RFC 3629 UTF-8 (such as Rust JSON strings containing emoji or CJK Extension B)
// to a Java UTF-16 jstring via NewString, avoiding Android CheckJNI crashes on 4-byte sequences
// that NewStringUTF (Modified UTF-8 / CESU-8) rejects.
static jstring utf8_to_jstring(JNIEnv* env, const char* utf8) {
    const jchar empty_char = 0;
    if (!utf8 || utf8[0] == '\0') {
        return (*env)->NewString(env, &empty_char, 0);
    }
    size_t byte_len = strlen(utf8);
    if (byte_len > (size_t)INT32_MAX / 2) {
        return (*env)->NewString(env, &empty_char, 0);
    }
    // Each UTF-8 byte expands to at most 1 UTF-16 code unit (4-byte UTF-8 -> 2 jchars).
    jchar* u16 = (jchar*)malloc(byte_len * sizeof(jchar));
    if (!u16) {
        return NULL;
    }
    const uint8_t* p = (const uint8_t*)utf8;
    const uint8_t* end = p + byte_len;
    jsize out_len = 0;
    while (p < end) {
        uint8_t b0 = *p++;
        if (b0 < 0x80u) {
            u16[out_len++] = (jchar)b0;
        } else if ((b0 & 0xE0u) == 0xC0u && p < end) {
            uint8_t b1 = *p;
            if ((b1 & 0xC0u) == 0x80u) {
                uint32_t cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(b1 & 0x3Fu);
                if (cp >= 0x80u) {
                    ++p;
                    u16[out_len++] = (jchar)cp;
                    continue;
                }
            }
            u16[out_len++] = (jchar)0xFFFDu;
        } else if ((b0 & 0xF0u) == 0xE0u && (size_t)(end - p) >= 2) {
            uint8_t b1 = p[0];
            uint8_t b2 = p[1];
            if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
                uint32_t cp = ((uint32_t)(b0 & 0x0Fu) << 12) |
                              ((uint32_t)(b1 & 0x3Fu) << 6) |
                              (uint32_t)(b2 & 0x3Fu);
                if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
                    p += 2;
                    u16[out_len++] = (jchar)cp;
                    continue;
                }
            }
            u16[out_len++] = (jchar)0xFFFDu;
        } else if ((b0 & 0xF8u) == 0xF0u && (size_t)(end - p) >= 3) {
            uint8_t b1 = p[0];
            uint8_t b2 = p[1];
            uint8_t b3 = p[2];
            if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
                uint32_t cp = ((uint32_t)(b0 & 0x07u) << 18) |
                              ((uint32_t)(b1 & 0x3Fu) << 12) |
                              ((uint32_t)(b2 & 0x3Fu) << 6) |
                              (uint32_t)(b3 & 0x3Fu);
                if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                    p += 3;
                    uint32_t v = cp - 0x10000u;
                    u16[out_len++] = (jchar)(0xD800u + (v >> 10));
                    u16[out_len++] = (jchar)(0xDC00u + (v & 0x3FFu));
                    continue;
                }
            }
            u16[out_len++] = (jchar)0xFFFDu;
        } else {
            u16[out_len++] = (jchar)0xFFFDu;
        }
    }
    jstring result = (*env)->NewString(env, u16, out_len);
    free(u16);
    return result;
}

// Convert a Java UTF-16 string to standard RFC 3629 UTF-8 instead of JNI Modified UTF-8
// (CESU-8), so supplementary characters (emoji, CJK Extension B such as U+20BB7) always pass
// Rust UTF-8 validation across both Android ART and desktop JVMs. Embedded NULs are replaced
// with spaces and lone surrogates are replaced with U+FFFD.
static char* jstring_to_utf8(JNIEnv* env, jstring jstr) {
    jsize len = (*env)->GetStringLength(env, jstr);
    if (jni_clear_if_exception(env) || len < 0) {
        return NULL;
    }
    if (len == 0) {
        char* empty = (char*)malloc(1);
        if (empty) {
            empty[0] = '\0';
        }
        return empty;
    }
    if ((size_t)len > (SIZE_MAX - 1) / 3) {
        return NULL;
    }
    const jchar* chars = (*env)->GetStringChars(env, jstr, NULL);
    if (jni_clear_if_exception(env) || !chars) {
        if (chars) {
            (*env)->ReleaseStringChars(env, jstr, chars);
            jni_clear_if_exception(env);
        }
        return NULL;
    }
    char* out = (char*)malloc((size_t)len * 3 + 1);
    if (!out) {
        (*env)->ReleaseStringChars(env, jstr, chars);
        return NULL;
    }
    size_t w = 0;
    for (jsize i = 0; i < len; ++i) {
        uint32_t u = (uint32_t)chars[i];
        if (u == 0) {
            // Preserve a separator instead of fusing tokens across an embedded NUL.
            out[w++] = ' ';
            continue;
        }
        if (u >= 0xD800u && u <= 0xDBFFu) {
            if (i + 1 < len) {
                uint32_t low = (uint32_t)chars[i + 1];
                if (low >= 0xDC00u && low <= 0xDFFFu) {
                    uint32_t cp = 0x10000u + (((u - 0xD800u) << 10) | (low - 0xDC00u));
                    ++i;
                    out[w++] = (char)(0xF0u | (cp >> 18));
                    out[w++] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
                    out[w++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
                    out[w++] = (char)(0x80u | (cp & 0x3Fu));
                    continue;
                }
            }
            out[w++] = (char)0xEFu;
            out[w++] = (char)0xBFu;
            out[w++] = (char)0xBDu;
        } else if (u >= 0xDC00u && u <= 0xDFFFu) {
            out[w++] = (char)0xEFu;
            out[w++] = (char)0xBFu;
            out[w++] = (char)0xBDu;
        } else if (u < 0x80u) {
            out[w++] = (char)u;
        } else if (u < 0x800u) {
            out[w++] = (char)(0xC0u | (u >> 6));
            out[w++] = (char)(0x80u | (u & 0x3Fu));
        } else {
            out[w++] = (char)(0xE0u | (u >> 12));
            out[w++] = (char)(0x80u | ((u >> 6) & 0x3Fu));
            out[w++] = (char)(0x80u | (u & 0x3Fu));
        }
    }
    out[w] = '\0';
    (*env)->ReleaseStringChars(env, jstr, chars);
    return out;
}

JNIEXPORT jint JNICALL
Java_io_bellbird_tts_EngineBridge_nativeStreamEnableAlignment(
    JNIEnv* env, jclass clazz, jlong ptr, jstring raw, jint trim
) {
    (void)clazz;
    if (!ptr || !raw || trim < 0 || jni_clear_if_exception(env)) return VOICE_ERR_INVALID_ARG;
    char* text = jstring_to_utf8(env, raw);
    VoiceStatus status = VOICE_ERR_INVALID_ARG;
    if (!jni_clear_if_exception(env) && text) {
        status = bellbird_stream_enable_alignment(
            (VoiceStreamHandle*)(uintptr_t)ptr, text, (uint32_t)trim, BELLBIRD_ALIGNMENT_WORD_DSP);
    }
    free(text);
    return (jint)status;
}

JNIEXPORT jint JNICALL
Java_io_bellbird_tts_EngineBridge_nativeBatchStreamEnableAlignment(
    JNIEnv* env, jclass clazz, jlong ptr, jobjectArray raw, jintArray leading
) {
    (void)clazz;
    if (!ptr || !raw || !leading || jni_clear_if_exception(env)) return VOICE_ERR_INVALID_ARG;
    jsize count = (*env)->GetArrayLength(env, raw);
    if (jni_clear_if_exception(env) || count < 1 || count > BELLBIRD_MAX_ALIGNMENT_OWNERS) {
        return VOICE_ERR_INVALID_ARG;
    }
    jsize trim_count = (*env)->GetArrayLength(env, leading);
    if (jni_clear_if_exception(env) || trim_count != count) return VOICE_ERR_INVALID_ARG;
    jint values[BELLBIRD_MAX_ALIGNMENT_OWNERS];
    (*env)->GetIntArrayRegion(env, leading, 0, count, values);
    if (jni_clear_if_exception(env)) return VOICE_ERR_INVALID_ARG;

    char* texts[BELLBIRD_MAX_ALIGNMENT_OWNERS] = {0};
    uint32_t trims[BELLBIRD_MAX_ALIGNMENT_OWNERS];
    VoiceStatus status = VOICE_ERR_INVALID_ARG;
    for (jsize i = 0; i < count; ++i) {
        if (values[i] < 0) goto cleanup;
        trims[i] = (uint32_t)values[i];
        jstring item = (jstring)(*env)->GetObjectArrayElement(env, raw, i);
        if (jni_clear_if_exception(env) || !item) {
            if (item) (*env)->DeleteLocalRef(env, item);
            goto cleanup;
        }
        texts[i] = jstring_to_utf8(env, item);
        (*env)->DeleteLocalRef(env, item);
        if (jni_clear_if_exception(env) || !texts[i]) goto cleanup;
    }
    status = bellbird_batch_stream_enable_alignment(
        (VoiceBatchStreamHandle*)(uintptr_t)ptr, (const char* const*)texts,
        trims, (size_t)count, BELLBIRD_ALIGNMENT_WORD_DSP);
cleanup:
    for (jsize i = 0; i < count; ++i) free(texts[i]);
    return (jint)status;
}

// Rust writes only into this call's stack buffer. Return an exact-size JVM copy.
static jintArray take_alignment_tokens(JNIEnv* env, jlong ptr, jint owner, jint cap, int batch) {
    if (!ptr || owner < 0 || owner >= BELLBIRD_MAX_ALIGNMENT_OWNERS || cap < 3 ||
        cap > BELLBIRD_MAX_ALIGNMENT_INTS || jni_clear_if_exception(env)) return NULL;
    int32_t tokens[BELLBIRD_MAX_ALIGNMENT_INTS];
    int32_t size = batch
        ? bellbird_batch_stream_take_alignment_tokens(
            (VoiceBatchStreamHandle*)(uintptr_t)ptr, (uint32_t)owner, tokens, (size_t)cap)
        : bellbird_stream_take_alignment_tokens(
            (VoiceStreamHandle*)(uintptr_t)ptr, tokens, (size_t)cap);
    if (size <= 0 || size > cap || size % 3 != 0) return NULL;
    jintArray result = (*env)->NewIntArray(env, size);
    if (jni_clear_if_exception(env) || !result) {
        if (result) (*env)->DeleteLocalRef(env, result);
        return NULL;
    }
    (*env)->SetIntArrayRegion(env, result, 0, size, tokens);
    if (jni_clear_if_exception(env)) {
        (*env)->DeleteLocalRef(env, result);
        return NULL;
    }
    return result;
}

JNIEXPORT jintArray JNICALL
Java_io_bellbird_tts_EngineBridge_nativeStreamTakeAlignmentTokens(
    JNIEnv* env, jclass clazz, jlong ptr, jint cap
) {
    (void)clazz;
    return take_alignment_tokens(env, ptr, 0, cap, 0);
}

JNIEXPORT jintArray JNICALL
Java_io_bellbird_tts_EngineBridge_nativeBatchStreamTakeAlignmentTokens(
    JNIEnv* env, jclass clazz, jlong ptr, jint local_idx, jint cap
) {
    (void)clazz;
    return take_alignment_tokens(env, ptr, local_idx, cap, 1);
}

JNIEXPORT jint JNICALL
Java_io_bellbird_tts_EngineBridge_nativeEnableAudiobookBuffer(
    JNIEnv* env, jclass clazz, jlong stream_ptr
) {
    (void)env;
    (void)clazz;
    return (jint)bellbird_stream_enable_audiobook((VoiceStreamHandle*)(uintptr_t)stream_ptr);
}

static jstring utf8_json_array_to_jstring(JNIEnv* env, const char* json) {
    if (!json) {
        jstring empty = (*env)->NewStringUTF(env, "[]");
        return jni_clear_if_exception(env) ? NULL : empty;
    }
    jstring result = utf8_to_jstring(env, json);
    if (jni_clear_if_exception(env)) {
        if (result) (*env)->DeleteLocalRef(env, result);
        return NULL;
    }
    if (!result) {
        jstring empty = (*env)->NewStringUTF(env, "[]");
        return jni_clear_if_exception(env) ? NULL : empty;
    }
    return result;
}

JNIEXPORT jstring JNICALL
Java_io_bellbird_tts_EngineBridge_nativeListStylePresetsJson(
    JNIEnv* env,
    jclass clazz
) {
    (void)clazz;
    char* json = bellbird_list_style_presets_json();
    jstring result = utf8_json_array_to_jstring(env, json);
    voice_free_string(json);
    return result;
}

JNIEXPORT jboolean JNICALL
Java_io_bellbird_tts_EngineBridge_nativeSupportsStyleControl(
    JNIEnv* env,
    jclass clazz
) {
    (void)env;
    (void)clazz;
    return bellbird_supports_style_control() != 0 ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_io_bellbird_tts_EngineBridge_nativeIsHtpActive(
    JNIEnv* env,
    jclass clazz
) {
    (void)env;
    (void)clazz;
    return bellbird_is_htp_active() != 0 ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_io_bellbird_tts_EngineBridge_nativeSupportsBatch4(
    JNIEnv* env,
    jclass clazz
) {
    (void)env;
    (void)clazz;
    return bellbird_supports_batch4() != 0 ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jlong JNICALL
Java_io_bellbird_tts_EngineBridge_nativeSynthesizeBatchStream(
    JNIEnv* env,
    jclass clazz,
    jobjectArray j_sentences,
    jstring j_voice_id,
    jfloat speech_rate,
    jstring j_control_prompt,
    jlong cancel_token_ptr,
    jintArray j_out_status
) {
    (void)clazz;
    if (!j_sentences || !j_voice_id) {
        write_status(env, j_out_status, VOICE_ERR_INVALID_ARG);
        return 0;
    }

    jsize count = (*env)->GetArrayLength(env, j_sentences);
    if (jni_clear_if_exception(env)) {
        write_status(env, j_out_status, VOICE_ERR_INVALID_ARG);
        return 0;
    }
    if (count <= 0 || count > BELLBIRD_MAX_BATCH_SENTENCES) {
        write_status(env, j_out_status, VOICE_ERR_INVALID_ARG);
        return 0;
    }

    char** utf8_sentences = (char**)calloc((size_t)count, sizeof(char*));
    if (!utf8_sentences) {
        write_status(env, j_out_status, VOICE_ERR_INTERNAL);
        return 0;
    }

    for (jsize i = 0; i < count; ++i) {
        jstring j_item = (jstring)(*env)->GetObjectArrayElement(env, j_sentences, i);
        if (jni_clear_if_exception(env) || !j_item) {
            if (j_item) (*env)->DeleteLocalRef(env, j_item);
            for (jsize k = 0; k < i; ++k) free(utf8_sentences[k]);
            free(utf8_sentences);
            write_status(env, j_out_status, VOICE_ERR_INVALID_ARG);
            return 0;
        }
        utf8_sentences[i] = jstring_to_utf8(env, j_item);
        (*env)->DeleteLocalRef(env, j_item);
        if (jni_clear_if_exception(env) || !utf8_sentences[i]) {
            for (jsize k = 0; k <= i; ++k) free(utf8_sentences[k]);
            free(utf8_sentences);
            write_status(env, j_out_status, VOICE_ERR_INTERNAL);
            return 0;
        }
    }

    char* control_prompt = NULL;
    if (j_control_prompt != NULL) {
        control_prompt = jstring_to_utf8(env, j_control_prompt);
        if (jni_clear_if_exception(env) || !control_prompt) {
            free(control_prompt);
            for (jsize k = 0; k < count; ++k) free(utf8_sentences[k]);
            free(utf8_sentences);
            write_status(env, j_out_status, VOICE_ERR_INTERNAL);
            return 0;
        }
    }

    char* voice_id = jstring_to_utf8(env, j_voice_id);
    if (jni_clear_if_exception(env) || !voice_id) {
        free(voice_id);
        free(control_prompt);
        for (jsize k = 0; k < count; ++k) free(utf8_sentences[k]);
        free(utf8_sentences);
        write_status(env, j_out_status, VOICE_ERR_INTERNAL);
        return 0;
    }

    VoiceBatchStreamHandle* handle = NULL;
    VoiceStatus status = bellbird_synthesize_batch_stream(
        (const char* const*)utf8_sentences,
        (size_t)count,
        voice_id,
        (float)speech_rate,
        control_prompt,
        (const VoiceCancelToken*)(uintptr_t)cancel_token_ptr,
        &handle
    );
    free(voice_id);

    free(control_prompt);
    for (jsize k = 0; k < count; ++k) free(utf8_sentences[k]);
    free(utf8_sentences);

    write_status(env, j_out_status, status);
    return (status == VOICE_OK) ? (jlong)(uintptr_t)handle : 0;
}

JNIEXPORT jint JNICALL
Java_io_bellbird_tts_EngineBridge_nativeBatchReadPcmInto(
    JNIEnv* env,
    jclass clazz,
    jlong batch_stream_ptr,
    jobject direct_buffer,
    jintArray j_out_meta,
    jdouble runway_seconds
) {
    (void)clazz;
    if (batch_stream_ptr == 0 || !direct_buffer || !j_out_meta) {
        return (jint)VOICE_ERR_INVALID_ARG;
    }
    jsize meta_len = (*env)->GetArrayLength(env, j_out_meta);
    if (jni_clear_if_exception(env) || meta_len < 4) {
        return (jint)VOICE_ERR_INVALID_ARG;
    }

    if (is_buffer_readonly(env, direct_buffer)) {
        return (jint)VOICE_ERR_INVALID_ARG;
    }
    uint8_t* buf_ptr = (uint8_t*)(*env)->GetDirectBufferAddress(env, direct_buffer);
    if (jni_clear_if_exception(env)) {
        return (jint)VOICE_ERR_INVALID_ARG;
    }
    jlong buf_cap = (*env)->GetDirectBufferCapacity(env, direct_buffer);
    if (jni_clear_if_exception(env)) {
        return (jint)VOICE_ERR_INVALID_ARG;
    }
    if (!buf_ptr || buf_cap <= 0 || buf_cap > INT32_MAX) {
        return (jint)VOICE_ERR_INVALID_ARG;
    }

    if (runway_seconds >= 0.0) {
        bellbird_batch_report_runway((VoiceBatchStreamHandle*)(uintptr_t)batch_stream_ptr, runway_seconds);
    }
    BellbirdBatchChunkMeta meta = {0, 0, 0, 0};
    VoiceStatus status = bellbird_batch_read_pcm_into(
        (VoiceBatchStreamHandle*)(uintptr_t)batch_stream_ptr,
        buf_ptr,
        (size_t)buf_cap,
        &meta
    );

    jint meta_arr[4] = {
        (jint)meta.bytes_written,
        (jint)meta.sentence_index,
        (jint)meta.sentence_done,
        (jint)meta.is_final
    };
    if (jni_clear_if_exception(env)) {
        return (jint)VOICE_ERR_INTERNAL;
    }
    (*env)->SetIntArrayRegion(env, j_out_meta, 0, 4, meta_arr);
    if (jni_clear_if_exception(env)) {
        return (jint)VOICE_ERR_INTERNAL;
    }
    return (jint)status;
}

JNIEXPORT void JNICALL
Java_io_bellbird_tts_EngineBridge_nativeBatchStreamFree(
    JNIEnv* env,
    jclass clazz,
    jlong batch_stream_ptr
) {
    (void)env;
    (void)clazz;
    if (batch_stream_ptr != 0) {
        bellbird_batch_stream_free((VoiceBatchStreamHandle*)(uintptr_t)batch_stream_ptr);
    }
}

JNIEXPORT jint JNICALL
Java_io_bellbird_tts_EngineBridge_nativeSetVoicesDir(
    JNIEnv* env,
    jclass clazz,
    jstring j_voices_dir
) {
    (void)clazz;
    if (!j_voices_dir) {
        return (jint)VOICE_ERR_INVALID_ARG;
    }
    char* voices_dir = jstring_to_utf8(env, j_voices_dir);
    if (jni_clear_if_exception(env) || !voices_dir) {
        free(voices_dir);
        return (jint)VOICE_ERR_INTERNAL;
    }
    VoiceStatus status = bellbird_set_voices_dir(voices_dir);
    free(voices_dir);
    return (jint)status;
}

JNIEXPORT jboolean JNICALL
Java_io_bellbird_tts_EngineBridge_nativeSupportsVoiceCloning(
    JNIEnv* env,
    jclass clazz
) {
    (void)env;
    (void)clazz;
    return bellbird_supports_voice_cloning() != 0 ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jstring JNICALL
Java_io_bellbird_tts_EngineBridge_nativeListCustomVoicesJson(
    JNIEnv* env,
    jclass clazz
) {
    (void)clazz;
    char* json = bellbird_list_custom_voices_json();
    jstring result = utf8_json_array_to_jstring(env, json);
    voice_free_string(json);
    return result;
}

JNIEXPORT jstring JNICALL
Java_io_bellbird_tts_EngineBridge_nativeCreateVoiceFromPcm(
    JNIEnv* env,
    jclass clazz,
    jstring j_display_name,
    jshortArray j_pcm,
    jint sample_rate,
    jstring j_language_tag,
    jlong cancel_token_ptr,
    jintArray j_out_status
) {
    (void)clazz;
    if (!j_display_name || !j_pcm || sample_rate <= 0) {
        write_status(env, j_out_status, VOICE_ERR_INVALID_ARG);
        return NULL;
    }
    jsize pcm_len = (*env)->GetArrayLength(env, j_pcm);
    if (jni_clear_if_exception(env) || pcm_len <= 0) {
        write_status(env, j_out_status, VOICE_ERR_INVALID_ARG);
        return NULL;
    }
    char* display_name = jstring_to_utf8(env, j_display_name);
    if (jni_clear_if_exception(env) || !display_name) {
        free(display_name);
        write_status(env, j_out_status, VOICE_ERR_INTERNAL);
        return NULL;
    }
    char* language_tag = NULL;
    if (j_language_tag != NULL) {
        language_tag = jstring_to_utf8(env, j_language_tag);
        if (jni_clear_if_exception(env) || !language_tag) {
            free(display_name);
            free(language_tag);
            write_status(env, j_out_status, VOICE_ERR_INTERNAL);
            return NULL;
        }
    }
    jshort* pcm_ptr = (*env)->GetShortArrayElements(env, j_pcm, NULL);
    if (jni_clear_if_exception(env) || !pcm_ptr) {
        free(display_name);
        free(language_tag);
        if (pcm_ptr) {
            (*env)->ReleaseShortArrayElements(env, j_pcm, pcm_ptr, JNI_ABORT);
            jni_clear_if_exception(env);
        }
        write_status(env, j_out_status, VOICE_ERR_INTERNAL);
        return NULL;
    }

    char* out_json = NULL;
    VoiceStatus status = bellbird_create_voice_from_pcm(
        display_name,
        (const int16_t*)pcm_ptr,
        (size_t)pcm_len,
        (uint32_t)sample_rate,
        language_tag,
        (const VoiceCancelToken*)(uintptr_t)cancel_token_ptr,
        &out_json
    );

    (*env)->ReleaseShortArrayElements(env, j_pcm, pcm_ptr, JNI_ABORT);
    jni_clear_if_exception(env);
    free(display_name);
    free(language_tag);

    write_status(env, j_out_status, status);
    if (status != VOICE_OK || !out_json) {
        if (out_json) {
            voice_free_string(out_json);
        }
        return NULL;
    }
    jstring result = utf8_to_jstring(env, out_json);
    voice_free_string(out_json);
    if (jni_clear_if_exception(env) || !result) {
        if (result) (*env)->DeleteLocalRef(env, result);
        write_status(env, j_out_status, VOICE_ERR_INTERNAL);
        return NULL;
    }
    return result;
}

JNIEXPORT jstring JNICALL
Java_io_bellbird_tts_EngineBridge_nativeCreateVoiceFromStyle(
    JNIEnv* env,
    jclass clazz,
    jstring j_display_name,
    jstring j_control_prompt,
    jstring j_language_tag,
    jlong cancel_token_ptr,
    jintArray j_out_status
) {
    (void)clazz;
    if (!j_display_name || !j_control_prompt) {
        write_status(env, j_out_status, VOICE_ERR_INVALID_ARG);
        return NULL;
    }
    char* display_name = jstring_to_utf8(env, j_display_name);
    if (jni_clear_if_exception(env) || !display_name) {
        free(display_name);
        write_status(env, j_out_status, VOICE_ERR_INTERNAL);
        return NULL;
    }
    char* control_prompt = jstring_to_utf8(env, j_control_prompt);
    if (jni_clear_if_exception(env) || !control_prompt) {
        free(display_name);
        free(control_prompt);
        write_status(env, j_out_status, VOICE_ERR_INTERNAL);
        return NULL;
    }
    char* language_tag = NULL;
    if (j_language_tag != NULL) {
        language_tag = jstring_to_utf8(env, j_language_tag);
        if (jni_clear_if_exception(env) || !language_tag) {
            free(display_name);
            free(control_prompt);
            free(language_tag);
            write_status(env, j_out_status, VOICE_ERR_INTERNAL);
            return NULL;
        }
    }

    char* out_json = NULL;
    VoiceStatus status = bellbird_create_voice_from_style(
        display_name,
        control_prompt,
        language_tag,
        (const VoiceCancelToken*)(uintptr_t)cancel_token_ptr,
        &out_json
    );

    free(display_name);
    free(control_prompt);
    free(language_tag);

    write_status(env, j_out_status, status);
    if (status != VOICE_OK || !out_json) {
        if (out_json) {
            voice_free_string(out_json);
        }
        return NULL;
    }
    jstring result = utf8_to_jstring(env, out_json);
    voice_free_string(out_json);
    if (jni_clear_if_exception(env) || !result) {
        if (result) (*env)->DeleteLocalRef(env, result);
        write_status(env, j_out_status, VOICE_ERR_INTERNAL);
        return NULL;
    }
    return result;
}

JNIEXPORT jint JNICALL
Java_io_bellbird_tts_EngineBridge_nativeDeleteCustomVoice(
    JNIEnv* env,
    jclass clazz,
    jstring j_voice_id
) {
    (void)clazz;
    if (!j_voice_id) {
        return (jint)VOICE_ERR_INVALID_ARG;
    }
    char* voice_id = jstring_to_utf8(env, j_voice_id);
    if (jni_clear_if_exception(env) || !voice_id) {
        free(voice_id);
        return (jint)VOICE_ERR_INTERNAL;
    }
    VoiceStatus status = bellbird_delete_custom_voice(voice_id);
    free(voice_id);
    return (jint)status;
}

JNIEXPORT jstring JNICALL
Java_io_bellbird_tts_EngineBridge_nativeRenameCustomVoice(
    JNIEnv* env,
    jclass clazz,
    jstring j_voice_id,
    jstring j_display_name,
    jintArray j_out_status
) {
    (void)clazz;
    if (!j_voice_id || !j_display_name) {
        write_status(env, j_out_status, VOICE_ERR_INVALID_ARG);
        return NULL;
    }
    char* voice_id = jstring_to_utf8(env, j_voice_id);
    if (jni_clear_if_exception(env) || !voice_id) {
        free(voice_id);
        write_status(env, j_out_status, VOICE_ERR_INTERNAL);
        return NULL;
    }
    char* display_name = jstring_to_utf8(env, j_display_name);
    if (jni_clear_if_exception(env) || !display_name) {
        free(voice_id);
        free(display_name);
        write_status(env, j_out_status, VOICE_ERR_INTERNAL);
        return NULL;
    }

    char* out_json = NULL;
    VoiceStatus status = bellbird_rename_custom_voice(voice_id, display_name, &out_json);
    free(voice_id);
    free(display_name);

    write_status(env, j_out_status, status);
    if (status != VOICE_OK || !out_json) {
        if (out_json) {
            voice_free_string(out_json);
        }
        return NULL;
    }
    jstring result = utf8_to_jstring(env, out_json);
    voice_free_string(out_json);
    if (jni_clear_if_exception(env) || !result) {
        if (result) (*env)->DeleteLocalRef(env, result);
        write_status(env, j_out_status, VOICE_ERR_INTERNAL);
        return NULL;
    }
    return result;
}

JNIEXPORT jstring JNICALL
Java_io_bellbird_tts_EngineBridge_nativeImportAnchorWav(
    JNIEnv* env,
    jclass clazz,
    jbyteArray j_wav_bytes,
    jstring j_display_name,
    jlong cancel_token_ptr,
    jintArray j_out_status
) {
    (void)clazz;
    if (!j_wav_bytes) {
        write_status(env, j_out_status, VOICE_ERR_INVALID_ARG);
        return NULL;
    }
    jsize wav_len = (*env)->GetArrayLength(env, j_wav_bytes);
    if (jni_clear_if_exception(env) || wav_len <= 0 || (size_t)wav_len > BELLBIRD_MAX_ANCHOR_WAV_BYTES) {
        write_status(env, j_out_status, VOICE_ERR_INVALID_ARG);
        return NULL;
    }
    char* display_name = NULL;
    if (j_display_name != NULL) {
        display_name = jstring_to_utf8(env, j_display_name);
        if (jni_clear_if_exception(env) || !display_name) {
            free(display_name);
            write_status(env, j_out_status, VOICE_ERR_INTERNAL);
            return NULL;
        }
    }
    jbyte* wav_ptr = (*env)->GetByteArrayElements(env, j_wav_bytes, NULL);
    if (jni_clear_if_exception(env) || !wav_ptr) {
        free(display_name);
        if (wav_ptr) {
            (*env)->ReleaseByteArrayElements(env, j_wav_bytes, wav_ptr, JNI_ABORT);
            jni_clear_if_exception(env);
        }
        write_status(env, j_out_status, VOICE_ERR_INTERNAL);
        return NULL;
    }

    char* out_json = NULL;
    VoiceStatus status = bellbird_import_anchor_wav(
        (const uint8_t*)wav_ptr,
        (size_t)wav_len,
        display_name,
        (const VoiceCancelToken*)(uintptr_t)cancel_token_ptr,
        &out_json
    );

    (*env)->ReleaseByteArrayElements(env, j_wav_bytes, wav_ptr, JNI_ABORT);
    jni_clear_if_exception(env);
    free(display_name);

    write_status(env, j_out_status, status);
    if (status != VOICE_OK || !out_json) {
        if (out_json) {
            voice_free_string(out_json);
        }
        return NULL;
    }
    jstring result = utf8_to_jstring(env, out_json);
    voice_free_string(out_json);
    if (jni_clear_if_exception(env) || !result) {
        if (result) (*env)->DeleteLocalRef(env, result);
        write_status(env, j_out_status, VOICE_ERR_INTERNAL);
        return NULL;
    }
    return result;
}

JNIEXPORT jbyteArray JNICALL
Java_io_bellbird_tts_EngineBridge_nativeExportAnchorWav(
    JNIEnv* env,
    jclass clazz,
    jstring j_voice_id,
    jboolean j_include_transcript,
    jintArray j_out_status
) {
    (void)clazz;
    if (!j_voice_id) {
        write_status(env, j_out_status, VOICE_ERR_INVALID_ARG);
        return NULL;
    }
    char* voice_id = jstring_to_utf8(env, j_voice_id);
    if (jni_clear_if_exception(env) || !voice_id) {
        free(voice_id);
        write_status(env, j_out_status, VOICE_ERR_INTERNAL);
        return NULL;
    }
    uint8_t* tmp = (uint8_t*)malloc(BELLBIRD_MAX_ANCHOR_WAV_BYTES);
    if (!tmp) {
        free(voice_id);
        write_status(env, j_out_status, VOICE_ERR_INTERNAL);
        return NULL;
    }
    size_t out_len = 0;
    VoiceStatus status = bellbird_export_anchor_wav(
        voice_id,
        j_include_transcript ? 1u : 0u,
        tmp,
        BELLBIRD_MAX_ANCHOR_WAV_BYTES,
        &out_len
    );
    free(voice_id);

    if (!write_status(env, j_out_status, status)) {
        free(tmp);
        return NULL;
    }
    if (status != VOICE_OK || out_len == 0 || out_len > BELLBIRD_MAX_ANCHOR_WAV_BYTES) {
        free(tmp);
        return NULL;
    }
    jbyteArray out_arr = (*env)->NewByteArray(env, (jsize)out_len);
    if (jni_clear_if_exception(env) || !out_arr) {
        if (out_arr) {
            (*env)->DeleteLocalRef(env, out_arr);
        }
        free(tmp);
        write_status(env, j_out_status, VOICE_ERR_INTERNAL);
        return NULL;
    }
    (*env)->SetByteArrayRegion(env, out_arr, 0, (jsize)out_len, (const jbyte*)tmp);
    free(tmp);
    if (jni_clear_if_exception(env)) {
        (*env)->DeleteLocalRef(env, out_arr);
        write_status(env, j_out_status, VOICE_ERR_INTERNAL);
        return NULL;
    }
    return out_arr;
}

JNIEXPORT jint JNICALL
Java_io_bellbird_tts_EngineBridge_nativeInitFromPath(
    JNIEnv* env,
    jclass clazz,
    jstring j_model_path,
    jstring j_cache_dir
) {
    (void)clazz;
    if (!j_model_path || !j_cache_dir) {
        return (jint)VOICE_ERR_INVALID_ARG;
    }
    char* model_path = jstring_to_utf8(env, j_model_path);
    if (jni_clear_if_exception(env) || !model_path) {
        free(model_path);
        return (jint)VOICE_ERR_INTERNAL;
    }
    char* cache_dir = jstring_to_utf8(env, j_cache_dir);
    if (jni_clear_if_exception(env) || !cache_dir) {
        free(model_path);
        free(cache_dir);
        return (jint)VOICE_ERR_INTERNAL;
    }
    VoiceStatus status = bellbird_init_native(model_path, -1, 0, 0, cache_dir);
    free(model_path);
    free(cache_dir);
    return (jint)status;
}

JNIEXPORT jint JNICALL
Java_io_bellbird_tts_EngineBridge_nativeInitFromFd(
    JNIEnv* env,
    jclass clazz,
    jint fd,
    jlong offset,
    jlong len,
    jstring j_cache_dir
) {
    (void)clazz;
    if (!j_cache_dir || offset < 0 || len < 0) {
        return (jint)VOICE_ERR_INVALID_ARG;
    }
    char* cache_dir = jstring_to_utf8(env, j_cache_dir);
    if (jni_clear_if_exception(env) || !cache_dir) {
        free(cache_dir);
        return (jint)VOICE_ERR_INTERNAL;
    }
    VoiceStatus status = bellbird_init_native(NULL, (int32_t)fd, (uint64_t)offset, (uint64_t)len, cache_dir);
    free(cache_dir);
    return (jint)status;
}

JNIEXPORT jstring JNICALL
Java_io_bellbird_tts_EngineBridge_nativeListVoicesJson(
    JNIEnv* env,
    jclass clazz
) {
    (void)clazz;
    char* json = voice_list_voices_json();
    jstring result = utf8_json_array_to_jstring(env, json);
    voice_free_string(json);
    return result;
}

JNIEXPORT jstring JNICALL
Java_io_bellbird_tts_EngineBridge_nativeListSupportedLanguagesJson(
    JNIEnv* env,
    jclass clazz
) {
    (void)clazz;
    char* json = bellbird_list_supported_languages_json();
    jstring result = utf8_json_array_to_jstring(env, json);
    voice_free_string(json);
    return result;
}

JNIEXPORT jlong JNICALL
Java_io_bellbird_tts_EngineBridge_nativeCancelTokenNew(
    JNIEnv* env,
    jclass clazz
) {
    (void)env;
    (void)clazz;
    return (jlong)(uintptr_t)voice_cancel_token_new();
}

JNIEXPORT void JNICALL
Java_io_bellbird_tts_EngineBridge_nativeCancel(
    JNIEnv* env,
    jclass clazz,
    jlong token_ptr
) {
    (void)env;
    (void)clazz;
    if (token_ptr != 0) {
        voice_cancel((const VoiceCancelToken*)(uintptr_t)token_ptr);
    }
}

JNIEXPORT void JNICALL
Java_io_bellbird_tts_EngineBridge_nativeCancelTokenFree(
    JNIEnv* env,
    jclass clazz,
    jlong token_ptr
) {
    (void)env;
    (void)clazz;
    if (token_ptr != 0) {
        voice_cancel_token_free((VoiceCancelToken*)(uintptr_t)token_ptr);
    }
}

static jlong synthesize_stream_impl(
    JNIEnv* env,
    jstring j_text,
    jstring j_voice_id,
    jfloat speech_rate,
    jint intent_mode,
    jstring j_control_prompt,
    jlong cancel_token_ptr,
    jintArray j_out_status,
    int use_control_entry
) {
    if (!j_text || !j_voice_id) {
        write_status(env, j_out_status, VOICE_ERR_INVALID_ARG);
        return 0;
    }

    char* text = jstring_to_utf8(env, j_text);
    if (jni_clear_if_exception(env) || !text) {
        free(text);
        write_status(env, j_out_status, VOICE_ERR_INTERNAL);
        return 0;
    }

    char* control_prompt = NULL;
    if (use_control_entry && j_control_prompt != NULL) {
        control_prompt = jstring_to_utf8(env, j_control_prompt);
        if (jni_clear_if_exception(env) || !control_prompt) {
            free(text);
            free(control_prompt);
            write_status(env, j_out_status, VOICE_ERR_INTERNAL);
            return 0;
        }
    }

    char* voice_id = jstring_to_utf8(env, j_voice_id);
    if (jni_clear_if_exception(env) || !voice_id) {
        free(text);
        free(control_prompt);
        free(voice_id);
        write_status(env, j_out_status, VOICE_ERR_INTERNAL);
        return 0;
    }

    VoiceStreamHandle* handle = NULL;
    VoiceStatus status;
    if (use_control_entry == 2) {
        if (intent_mode < 0 || intent_mode > 255) {
            status = VOICE_ERR_INVALID_ARG;
        } else {
            status = bellbird_synthesize_stream_with_intent(
                text,
                voice_id,
                (float)speech_rate,
                (uint8_t)intent_mode,
                control_prompt,
                (const VoiceCancelToken*)(uintptr_t)cancel_token_ptr,
                &handle
            );
        }
    } else if (use_control_entry == 1) {
        status = bellbird_synthesize_stream_with_control(
            text,
            voice_id,
            (float)speech_rate,
            control_prompt,
            (const VoiceCancelToken*)(uintptr_t)cancel_token_ptr,
            &handle
        );
    } else {
        status = voice_synthesize_stream(
            text,
            voice_id,
            (float)speech_rate,
            (const VoiceCancelToken*)(uintptr_t)cancel_token_ptr,
            &handle
        );
    }

    free(text);
    free(control_prompt);
    free(voice_id);

    write_status(env, j_out_status, status);
    return (status == VOICE_OK) ? (jlong)(uintptr_t)handle : 0;
}

JNIEXPORT jlong JNICALL
Java_io_bellbird_tts_EngineBridge_nativeSynthesizeStream(
    JNIEnv* env,
    jclass clazz,
    jstring j_text,
    jstring j_voice_id,
    jfloat speech_rate,
    jlong cancel_token_ptr,
    jintArray j_out_status
) {
    (void)clazz;
    return synthesize_stream_impl(
        env, j_text, j_voice_id, speech_rate, 0, NULL, cancel_token_ptr, j_out_status, 0
    );
}

JNIEXPORT jlong JNICALL
Java_io_bellbird_tts_EngineBridge_nativeSynthesizeStreamWithControl(
    JNIEnv* env,
    jclass clazz,
    jstring j_text,
    jstring j_voice_id,
    jfloat speech_rate,
    jstring j_control_prompt,
    jlong cancel_token_ptr,
    jintArray j_out_status
) {
    (void)clazz;
    return synthesize_stream_impl(
        env, j_text, j_voice_id, speech_rate, 0, j_control_prompt, cancel_token_ptr, j_out_status, 1
    );
}

JNIEXPORT jlong JNICALL
Java_io_bellbird_tts_EngineBridge_nativeSynthesizeStreamWithIntent(
    JNIEnv* env,
    jclass clazz,
    jstring j_text,
    jstring j_voice_id,
    jfloat speech_rate,
    jint intent_mode,
    jstring j_control_prompt,
    jlong cancel_token_ptr,
    jintArray j_out_status
) {
    (void)clazz;
    return synthesize_stream_impl(
        env, j_text, j_voice_id, speech_rate, intent_mode, j_control_prompt, cancel_token_ptr, j_out_status, 2
    );
}

JNIEXPORT jint JNICALL
Java_io_bellbird_tts_EngineBridge_nativeReadPcmInto(
    JNIEnv* env,
    jclass clazz,
    jlong stream_ptr,
    jobject direct_buffer,
    jintArray j_out_meta
) {
    (void)clazz;
    if (stream_ptr == 0 || !direct_buffer || !j_out_meta) {
        return (jint)VOICE_ERR_INVALID_ARG;
    }
    jsize meta_len = (*env)->GetArrayLength(env, j_out_meta);
    if (jni_clear_if_exception(env) || meta_len < 2) {
        return (jint)VOICE_ERR_INVALID_ARG;
    }

    if (is_buffer_readonly(env, direct_buffer)) {
        return (jint)VOICE_ERR_INVALID_ARG;
    }
    uint8_t* buf_ptr = (uint8_t*)(*env)->GetDirectBufferAddress(env, direct_buffer);
    if (jni_clear_if_exception(env)) {
        return (jint)VOICE_ERR_INVALID_ARG;
    }
    jlong buf_cap = (*env)->GetDirectBufferCapacity(env, direct_buffer);
    if (jni_clear_if_exception(env)) {
        return (jint)VOICE_ERR_INVALID_ARG;
    }
    if (!buf_ptr || buf_cap <= 0 || buf_cap > INT32_MAX) {
        return (jint)VOICE_ERR_INVALID_ARG;
    }

    VoiceChunkMeta meta = {0, 0};
    VoiceStatus status = voice_read_pcm_into(
        (VoiceStreamHandle*)(uintptr_t)stream_ptr,
        buf_ptr,
        (size_t)buf_cap,
        &meta
    );

    jint meta_arr[2] = { (jint)meta.bytes_written, (jint)meta.is_final };
    if (jni_clear_if_exception(env)) {
        return (jint)VOICE_ERR_INTERNAL;
    }
    (*env)->SetIntArrayRegion(env, j_out_meta, 0, 2, meta_arr);
    if (jni_clear_if_exception(env)) {
        return (jint)VOICE_ERR_INTERNAL;
    }
    return (jint)status;
}

JNIEXPORT void JNICALL
Java_io_bellbird_tts_EngineBridge_nativeStreamFree(
    JNIEnv* env,
    jclass clazz,
    jlong stream_ptr
) {
    (void)env;
    (void)clazz;
    if (stream_ptr != 0) {
        voice_stream_free((VoiceStreamHandle*)(uintptr_t)stream_ptr);
    }
}

JNIEXPORT void JNICALL
Java_io_bellbird_tts_EngineBridge_nativeNotifyThermalStatus(
    JNIEnv* env,
    jclass clazz,
    jint level
) {
    (void)env;
    (void)clazz;
    if (level < 0) level = 0;
    if (level > 4) level = 4;
    voice_notify_thermal_status((uint8_t)level);
}

JNIEXPORT jlong JNICALL
Java_io_bellbird_tts_EngineBridge_nativeOpenSelfCheck(JNIEnv *env, jclass clazz) {
    (void)env;
    (void)clazz;
    return (jlong)(uintptr_t)bellbird_open_self_check();
}

JNIEXPORT jdoubleArray JNICALL
Java_io_bellbird_tts_EngineBridge_nativeObservation(JNIEnv *env, jclass clazz, jlong handle) {
    (void)clazz;
    jdouble values[BELLBIRD_MAX_OBSERVATION_LEN];
    const size_t capacity = sizeof(values) / sizeof(values[0]);
    const size_t n = bellbird_observation((const VoiceStreamHandle *)(uintptr_t)handle, values, capacity);
    if (!n || n > capacity) return NULL;
    jdoubleArray out = (*env)->NewDoubleArray(env, (jsize)n);
    if (jni_clear_if_exception(env) || !out) {
        if (out) (*env)->DeleteLocalRef(env, out);
        return NULL;
    }
    (*env)->SetDoubleArrayRegion(env, out, 0, (jsize)n, values);
    if (jni_clear_if_exception(env)) {
        (*env)->DeleteLocalRef(env, out);
        return NULL;
    }
    return out;
}

JNIEXPORT jlong JNICALL
Java_io_bellbird_tts_EngineBridge_nativeInstallBreadcrumb(JNIEnv *env, jclass clazz, jint fd) {
    (void)env;
    (void)clazz;
#if defined(__unix__) || defined(__APPLE__)
    return bellbird_install_breadcrumb(fd);
#else
    (void)fd;
    return -1;
#endif
}

JNIEXPORT jint JNICALL
Java_io_bellbird_tts_EngineBridge_nativeOutputSampleRate(JNIEnv* env, jclass clazz) {
    (void)env;
    (void)clazz;
    return (jint)bellbird_output_sample_rate();
}

JNIEXPORT jint JNICALL
Java_io_bellbird_tts_EngineBridge_nativeResetEngine(JNIEnv* env, jclass clazz) {
    (void)env;
    (void)clazz;
    return (jint)bellbird_reset_engine();
}

JNIEXPORT jint JNICALL
Java_io_bellbird_tts_EngineBridge_nativeModelModality(JNIEnv* env, jclass clazz) {
    (void)env;
    (void)clazz;
    return (jint)bellbird_model_modality();
}

static jmethodID g_buffer_is_readonly_mid = NULL;

static jmethodID get_buffer_is_readonly_mid(JNIEnv* env) {
    jmethodID mid = __atomic_load_n(&g_buffer_is_readonly_mid, __ATOMIC_ACQUIRE);
    if (mid) {
        return mid;
    }
    jclass buf_cls = (*env)->FindClass(env, "java/nio/Buffer");
    if (jni_clear_if_exception(env) || !buf_cls) {
        if (buf_cls) {
            (*env)->DeleteLocalRef(env, buf_cls);
        }
        return NULL;
    }
    mid = (*env)->GetMethodID(env, buf_cls, "isReadOnly", "()Z");
    (*env)->DeleteLocalRef(env, buf_cls);
    if (jni_clear_if_exception(env) || !mid) {
        return NULL;
    }
    // java/nio/Buffer is a bootstrap class kept loaded for the lifetime of the JVM.
    __atomic_store_n(&g_buffer_is_readonly_mid, mid, __ATOMIC_RELEASE);
    return mid;
}

static int is_buffer_readonly(JNIEnv* env, jobject buf) {
    if (!buf || jni_clear_if_exception(env)) {
        return 1;
    }
    jmethodID mid = get_buffer_is_readonly_mid(env);
    if (!mid) {
        return 1;
    }
    jboolean ro = (*env)->CallBooleanMethod(env, buf, mid);
    if (jni_clear_if_exception(env)) {
        return 1;
    }
    return ro == JNI_TRUE;
}

static int validate_int_array_len(JNIEnv* env, jintArray arr, jsize min_len) {
    if (!arr || jni_clear_if_exception(env)) return 0;
    jsize len = (*env)->GetArrayLength(env, arr);
    return !jni_clear_if_exception(env) && len >= min_len;
}

JNIEXPORT jstring JNICALL
Java_io_bellbird_tts_EngineBridge_nativeMusicCapabilitiesJson(
    JNIEnv* env,
    jclass clazz
) {
    (void)clazz;
    if (jni_clear_if_exception(env)) {
        return NULL;
    }
    char* json = bellbird_music_capabilities_json();
    if (!json) {
        return NULL;
    }
    jstring result = utf8_to_jstring(env, json);
    voice_free_string(json);
    if (jni_clear_if_exception(env)) {
        if (result) (*env)->DeleteLocalRef(env, result);
        return NULL;
    }
    return result;
}

JNIEXPORT jlong JNICALL
Java_io_bellbird_tts_EngineBridge_nativeMusicRecommendedDurationMs(
    JNIEnv* env,
    jclass clazz
) {
    (void)env;
    (void)clazz;
    return (jlong)bellbird_music_recommended_duration_ms();
}

JNIEXPORT jlong JNICALL
Java_io_bellbird_tts_EngineBridge_nativeMusicResolveDurationMs(
    JNIEnv* env,
    jclass clazz,
    jstring j_request_json
) {
    (void)clazz;
    if (!j_request_json || jni_clear_if_exception(env)) {
        return 0;
    }
    char* req_json = jstring_to_utf8(env, j_request_json);
    if (jni_clear_if_exception(env) || !req_json) {
        free(req_json);
        return 0;
    }
    uint32_t ms = bellbird_music_resolve_duration_ms(req_json);
    free(req_json);
    return (jlong)ms;
}

JNIEXPORT jlong JNICALL
Java_io_bellbird_tts_EngineBridge_nativeMusicOpenStream(
    JNIEnv* env,
    jclass clazz,
    jstring j_request_json,
    jlong cancel_token_ptr,
    jintArray j_out_status
) {
    (void)clazz;
    if (!validate_int_array_len(env, j_out_status, 1)) {
        return 0;
    }
    write_status(env, j_out_status, VOICE_ERR_INVALID_ARG);
    if (!j_request_json || jni_clear_if_exception(env)) {
        return 0;
    }
    char* req_json = jstring_to_utf8(env, j_request_json);
    if (jni_clear_if_exception(env) || !req_json) {
        free(req_json);
        write_status(env, j_out_status, VOICE_ERR_INTERNAL);
        return 0;
    }
    BellbirdMusicStreamHandle* handle = NULL;
    VoiceStatus status = bellbird_music_open_stream(
        req_json,
        (const VoiceCancelToken*)(uintptr_t)cancel_token_ptr,
        &handle
    );
    free(req_json);
    write_status(env, j_out_status, status);
    return (status == VOICE_OK) ? (jlong)(uintptr_t)handle : 0;
}

JNIEXPORT jlong JNICALL
Java_io_bellbird_tts_EngineBridge_nativeMusicOpenSelfCheck(
    JNIEnv* env,
    jclass clazz,
    jlong cancel_token_ptr,
    jintArray j_out_status
) {
    (void)clazz;
    if (!validate_int_array_len(env, j_out_status, 1)) {
        return 0;
    }
    write_status(env, j_out_status, VOICE_ERR_INVALID_ARG);
    BellbirdMusicStreamHandle* handle = NULL;
    VoiceStatus status = bellbird_music_open_self_check(
        (const VoiceCancelToken*)(uintptr_t)cancel_token_ptr,
        &handle
    );
    write_status(env, j_out_status, status);
    return (status == VOICE_OK) ? (jlong)(uintptr_t)handle : 0;
}

JNIEXPORT jint JNICALL
Java_io_bellbird_tts_EngineBridge_nativeMusicReadPcmInto(
    JNIEnv* env,
    jclass clazz,
    jlong stream_ptr,
    jobject direct_buffer,
    jintArray j_out_meta
) {
    (void)clazz;
    if (stream_ptr == 0 || !direct_buffer || !validate_int_array_len(env, j_out_meta, 2)) {
        return (jint)VOICE_ERR_INVALID_ARG;
    }
    if (is_buffer_readonly(env, direct_buffer)) {
        return (jint)VOICE_ERR_INVALID_ARG;
    }
    uint8_t* buf_ptr = (uint8_t*)(*env)->GetDirectBufferAddress(env, direct_buffer);
    if (jni_clear_if_exception(env)) {
        return (jint)VOICE_ERR_INVALID_ARG;
    }
    jlong buf_cap = (*env)->GetDirectBufferCapacity(env, direct_buffer);
    if (jni_clear_if_exception(env)) {
        return (jint)VOICE_ERR_INVALID_ARG;
    }
    if (!buf_ptr || buf_cap < 4 || buf_cap > INT32_MAX) {
        return (jint)VOICE_ERR_INVALID_ARG;
    }
    VoiceChunkMeta meta = {0, 0};
    VoiceStatus status = bellbird_music_read_pcm_into(
        (BellbirdMusicStreamHandle*)(uintptr_t)stream_ptr,
        buf_ptr,
        (size_t)buf_cap,
        &meta
    );
    jint meta_arr[2] = { (jint)meta.bytes_written, (jint)meta.is_final };
    if (jni_clear_if_exception(env)) {
        return (jint)VOICE_ERR_INTERNAL;
    }
    (*env)->SetIntArrayRegion(env, j_out_meta, 0, 2, meta_arr);
    if (jni_clear_if_exception(env)) {
        return (jint)VOICE_ERR_INTERNAL;
    }
    return (jint)status;
}

JNIEXPORT jint JNICALL
Java_io_bellbird_tts_EngineBridge_nativeMusicGetProgress(
    JNIEnv* env,
    jclass clazz,
    jlong stream_ptr,
    jlongArray j_out_progress
) {
    (void)clazz;
    if (stream_ptr == 0 || !j_out_progress || jni_clear_if_exception(env)) {
        return (jint)VOICE_ERR_INVALID_ARG;
    }
    jsize out_len = (*env)->GetArrayLength(env, j_out_progress);
    if (jni_clear_if_exception(env) || out_len < 4) {
        return (jint)VOICE_ERR_INVALID_ARG;
    }
    BellbirdMusicProgress prog = {0};
    VoiceStatus status = bellbird_music_get_progress(
        (const BellbirdMusicStreamHandle*)(uintptr_t)stream_ptr,
        &prog
    );
    if (jni_clear_if_exception(env)) {
        return (jint)VOICE_ERR_INTERNAL;
    }
    if (status == VOICE_OK) {
        jlong vals[5] = {
            (jlong)prog.stage,
            (jlong)prog.current,
            (jlong)prog.total,
            (jlong)prog.emitted_samples,
            (jlong)prog.flags,
        };
        jsize copy_len = (out_len >= 5) ? 5 : 4;
        (*env)->SetLongArrayRegion(env, j_out_progress, 0, copy_len, vals);
        if (jni_clear_if_exception(env)) {
            return (jint)VOICE_ERR_INTERNAL;
        }
    }
    return (jint)status;
}

JNIEXPORT void JNICALL
Java_io_bellbird_tts_EngineBridge_nativeMusicStreamFree(
    JNIEnv* env,
    jclass clazz,
    jlong stream_ptr
) {
    (void)env;
    (void)clazz;
    if (stream_ptr != 0) {
        bellbird_music_stream_free((BellbirdMusicStreamHandle*)(uintptr_t)stream_ptr);
    }
}

JNIEXPORT jint JNICALL
Java_io_bellbird_tts_EngineBridge_nativeModelFamily(
    JNIEnv* env,
    jclass clazz
) {
    (void)env;
    (void)clazz;
    return (jint)bellbird_model_family();
}

JNIEXPORT jintArray JNICALL
Java_io_bellbird_tts_EngineBridge_nativeActiveAccelInfo(
    JNIEnv* env,
    jclass clazz
) {
    (void)clazz;
    int32_t values[4] = {0, 0, 0, -1};
    size_t len = bellbird_active_accel_info(values, 4);
    if (len == 0 || len > 4) {
        return NULL;
    }
    if (jni_clear_if_exception(env)) {
        return NULL;
    }
    jintArray out = (*env)->NewIntArray(env, (jsize)len);
    if (jni_clear_if_exception(env) || !out) {
        if (out) (*env)->DeleteLocalRef(env, out);
        return NULL;
    }
    (*env)->SetIntArrayRegion(env, out, 0, (jsize)len, (const jint*)values);
    if (jni_clear_if_exception(env)) {
        (*env)->DeleteLocalRef(env, out);
        return NULL;
    }
    return out;
}

JNIEXPORT void JNICALL
Java_io_bellbird_tts_EngineBridge_nativePerfCaptureSet(
    JNIEnv* env,
    jclass clazz,
    jboolean enabled
) {
    (void)env;
    (void)clazz;
    bellbird_perf_capture_set(enabled ? 1u : 0u);
}

JNIEXPORT jboolean JNICALL
Java_io_bellbird_tts_EngineBridge_nativePerfEnabled(
    JNIEnv* env,
    jclass clazz
) {
    (void)env;
    (void)clazz;
    return bellbird_perf_enabled_v1() ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_io_bellbird_tts_EngineBridge_nativePerfEmit(
    JNIEnv* env,
    jclass clazz,
    jstring j_line
) {
    (void)clazz;
    if (!j_line) {
        return JNI_FALSE;
    }
    jsize utf16_len = (*env)->GetStringLength(env, j_line);
    if (jni_clear_if_exception(env)) {
        return JNI_FALSE;
    }
    if (utf16_len <= 0 || utf16_len > 512) {
        return JNI_FALSE;
    }
    char* utf8 = jstring_to_utf8(env, j_line);
    if (jni_clear_if_exception(env) || !utf8) {
        free(utf8);
        return JNI_FALSE;
    }
    size_t byte_len = strlen(utf8);
    jboolean accepted = JNI_FALSE;
    if (byte_len > 0 && byte_len <= 512) {
        accepted = bellbird_perf_emit_v1(utf8) ? JNI_TRUE : JNI_FALSE;
    }
    free(utf8);
    return accepted;
}

JNIEXPORT jstring JNICALL
Java_io_bellbird_tts_EngineBridge_nativePerfDrain(
    JNIEnv* env,
    jclass clazz,
    jint max_bytes
) {
    (void)clazz;
    if (max_bytes <= 0) {
        return NULL;
    }
    size_t cap = (size_t)max_bytes;
    if (cap > 32768u) {
        cap = 32768u;
    }
    uint8_t* buf = (uint8_t*)malloc(cap + 1u);
    if (!buf) {
        return NULL;
    }
    size_t n = bellbird_perf_drain(buf, cap);
    if (n == 0) {
        free(buf);
        return NULL;
    }
    buf[n] = '\0';
    jstring result = utf8_to_jstring(env, (const char*)buf);
    free(buf);
    if (jni_clear_if_exception(env)) {
        if (result) (*env)->DeleteLocalRef(env, result);
        return NULL;
    }
    return result;
}
