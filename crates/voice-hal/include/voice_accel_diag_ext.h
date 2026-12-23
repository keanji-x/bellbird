#ifndef VOICE_ACCEL_DIAG_EXT_H
#define VOICE_ACCEL_DIAG_EXT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Optional private diagnostic extension for ABI v3 accelerator plugins.
 * Kept strictly separate from the frozen crates/voice-hal/include/voice_accel_plugin.h.
 *
 * Plugins that export `voice_accel_set_diag_sink_v3` receive a pure-numeric, lock-free,
 * allocation-free, non-unwinding callback registered by the host before `voice_accel_probe_v3`.
 * Older plugins lacking this symbol continue to load cleanly with zero behavior change. */

#define VOICE_ACCEL_DIAG_EXT_VERSION 1u

#define VOICE_ACCEL_DIAG_UNKNOWN_COUNT 0xFFFFFFFFu

/* Backend identifiers (closed numeric enum). */
#define VOICE_ACCEL_DIAG_BACKEND_UNKNOWN 0u
#define VOICE_ACCEL_DIAG_BACKEND_QNN     1u
#define VOICE_ACCEL_DIAG_BACKEND_LITERT  2u
#define VOICE_ACCEL_DIAG_BACKEND_VULKAN  3u

/* Dispatch library presence state (closed numeric enum). */
#define VOICE_ACCEL_DIAG_DISPATCH_UNKNOWN 0u
#define VOICE_ACCEL_DIAG_DISPATCH_MISSING 1u
#define VOICE_ACCEL_DIAG_DISPATCH_PRESENT 2u

/* Selected adapter / accelerator identifiers for LiteRT (closed numeric enum). */
#define VOICE_ACCEL_DIAG_ADAPTER_NONE                 0u
#define VOICE_ACCEL_DIAG_ADAPTER_MTK_USDK             1u
#define VOICE_ACCEL_DIAG_ADAPTER_MTK_MGVI             2u
#define VOICE_ACCEL_DIAG_ADAPTER_MTK_USDK_10          3u
#define VOICE_ACCEL_DIAG_ADAPTER_MTK_USDK_9           4u
#define VOICE_ACCEL_DIAG_ADAPTER_MTK_USDK_8           5u
#define VOICE_ACCEL_DIAG_ADAPTER_MTK_NEURON           6u
#define VOICE_ACCEL_DIAG_ADAPTER_GOOGLE_EDGETPU       10u
#define VOICE_ACCEL_DIAG_ADAPTER_GOOGLE_EDGETPU_CLI   11u
#define VOICE_ACCEL_DIAG_ADAPTER_GOOGLE_DARWINN       12u
#define VOICE_ACCEL_DIAG_ADAPTER_GOOGLE_TENSOR_TPU    13u
#define VOICE_ACCEL_DIAG_ADAPTER_GPU_OPENCL           20u
#define VOICE_ACCEL_DIAG_ADAPTER_CPU_HOST             21u

/* LiteRT probe bitmask (attempted vs success bits). */
#define VOICE_ACCEL_DIAG_PROBE_LITERT_SO              (1u << 0)
#define VOICE_ACCEL_DIAG_PROBE_MTK_DISPATCH           (1u << 1)
#define VOICE_ACCEL_DIAG_PROBE_MTK_USDK               (1u << 2)
#define VOICE_ACCEL_DIAG_PROBE_MTK_MGVI               (1u << 3)
#define VOICE_ACCEL_DIAG_PROBE_MTK_USDK_10            (1u << 4)
#define VOICE_ACCEL_DIAG_PROBE_MTK_USDK_9             (1u << 5)
#define VOICE_ACCEL_DIAG_PROBE_MTK_USDK_8             (1u << 6)
#define VOICE_ACCEL_DIAG_PROBE_MTK_NEURON             (1u << 7)
#define VOICE_ACCEL_DIAG_PROBE_GOOGLE_DISPATCH        (1u << 8)
#define VOICE_ACCEL_DIAG_PROBE_GPU_ACCEL              (1u << 9)
#define VOICE_ACCEL_DIAG_PROBE_GOOGLE_EDGETPU         (1u << 10)
#define VOICE_ACCEL_DIAG_PROBE_GOOGLE_EDGETPU_CLI     (1u << 11)
#define VOICE_ACCEL_DIAG_PROBE_GOOGLE_DARWINN         (1u << 12)
#define VOICE_ACCEL_DIAG_PROBE_GOOGLE_TENSOR_TPU      (1u << 13)

/* Plugin execution checkpoints (closed numeric enum, 1..=17). */
#define VOICE_ACCEL_DIAG_STEP_NONE                    0u
#define VOICE_ACCEL_DIAG_STEP_PROBE                   1u
#define VOICE_ACCEL_DIAG_STEP_MANIFEST_VERIFY         2u
#define VOICE_ACCEL_DIAG_STEP_MODEL_MMAP              3u
#define VOICE_ACCEL_DIAG_STEP_CREATE_ENV              4u
#define VOICE_ACCEL_DIAG_STEP_CREATE_MODEL            5u
#define VOICE_ACCEL_DIAG_STEP_REFLECT_IO              6u
#define VOICE_ACCEL_DIAG_STEP_CREATE_OPTIONS          7u
#define VOICE_ACCEL_DIAG_STEP_WAIT_COMPILE_LOCK       8u
#define VOICE_ACCEL_DIAG_STEP_COMPILE                 9u
#define VOICE_ACCEL_DIAG_STEP_CHECK_FULL_ACCELERATION 10u
#define VOICE_ACCEL_DIAG_STEP_READ_DELEGATION_METRICS 11u
#define VOICE_ACCEL_DIAG_STEP_ALLOC_INPUT             12u
#define VOICE_ACCEL_DIAG_STEP_ALLOC_OUTPUT            13u
#define VOICE_ACCEL_DIAG_STEP_MADVISE                 14u
#define VOICE_ACCEL_DIAG_STEP_OPEN_DONE               15u
#define VOICE_ACCEL_DIAG_STEP_RUN                     16u
#define VOICE_ACCEL_DIAG_STEP_DESTROY                 17u

/* Pure numeric, pointer-free event payload (32 bytes, 4-byte aligned). */
typedef struct {
    uint16_t version;              /* must equal VOICE_ACCEL_DIAG_EXT_VERSION (1u) */
    uint8_t  backend;              /* VOICE_ACCEL_DIAG_BACKEND_* */
    uint8_t  step;                 /* VOICE_ACCEL_DIAG_STEP_* */
    uint8_t  is_failure;           /* 0 = checkpoint entry/update, 1 = terminal failure */
    uint8_t  dispatch_present;     /* VOICE_ACCEL_DIAG_DISPATCH_* */
    uint8_t  selected_adapter;     /* VOICE_ACCEL_DIAG_ADAPTER_* */
    uint8_t  reserved;             /* must be 0 */
    int32_t  accel_status;         /* VOICE_ACCEL_* status code (0 = ok/none) */
    int32_t  vendor_status;        /* LiteRtStatus / vendor code / errno (0 = ok/none) */
    uint32_t delegated_nodes;      /* VOICE_ACCEL_DIAG_UNKNOWN_COUNT if unknown */
    uint32_t total_nodes;          /* VOICE_ACCEL_DIAG_UNKNOWN_COUNT if unknown */
    uint32_t probe_attempted_bits; /* VOICE_ACCEL_DIAG_PROBE_* bitmask */
    uint32_t probe_success_bits;   /* VOICE_ACCEL_DIAG_PROBE_* bitmask */
} VoiceAccelDiagEvent;

#if defined(__cplusplus)
static_assert(sizeof(VoiceAccelDiagEvent) == 32, "VoiceAccelDiagEvent must be 32 bytes");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(VoiceAccelDiagEvent) == 32, "VoiceAccelDiagEvent must be 32 bytes");
#endif

/* Pure numeric, allocation-free, lock-free, non-unwinding callback. */
typedef void (*VoiceAccelDiagSinkFn)(const VoiceAccelDiagEvent* event);

/* Optional symbol exported by plugins supporting diagnostic checkpoints.
 * Passing NULL clears the sink. Returns VOICE_ACCEL_OK (0) on success. */
int32_t voice_accel_set_diag_sink_v3(VoiceAccelDiagSinkFn sink);

#ifdef __cplusplus
}
#endif

#endif /* VOICE_ACCEL_DIAG_EXT_H */
