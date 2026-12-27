#ifndef BELLBIRD_COREML_BRIDGE_H
#define BELLBIRD_COREML_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

static constexpr int32_t BB_CML_DTYPE_F32 = 0;
static constexpr int32_t BB_CML_DTYPE_F16 = 1;

/* Never expose MLComputeUnitsAll: ANE subgraphs and vocoder must lock explicit units. */
static constexpr int32_t BB_CML_CU_CPU_AND_NE = 1;
static constexpr int32_t BB_CML_CU_CPU_AND_GPU = 2;

typedef struct BbCmlPredictTiming {
    uint64_t setup_us;
    uint64_t exec_us;
    uint64_t copy_us;
} BbCmlPredictTiming;

typedef struct BbCmlTensorIn {
    const char* name;
    int32_t dtype;
    uint32_t rank;
    uint32_t dims[4];
    const void* data;
    size_t numel;
} BbCmlTensorIn;

typedef struct BbCmlTensorOut {
    const char* name;
    int32_t dtype;
    uint32_t rank;
    uint32_t dims[4];
    void* data;
    size_t numel;
} BbCmlTensorOut;

typedef struct BbCmlPlanSummary {
    uint64_t total_ops;
    uint64_t ane_ops;
    uint64_t gpu_ops;
    uint64_t cpu_ops;
    uint64_t other_ops;
    double ane_cost_fraction;
    uint8_t used_cost_weights;
    uint8_t _pad[7];
} BbCmlPlanSummary;

void* bb_coreml_open(
    const char* mlmodelc_path,
    const char* fn_name,
    int32_t compute_units,
    char* err_buf,
    size_t err_cap
);

void bb_coreml_close(void* handle);

int32_t bb_coreml_predict(
    void* handle,
    const BbCmlTensorIn* ins,
    size_t n_ins,
    BbCmlTensorOut* outs,
    size_t n_outs,
    BbCmlPredictTiming* timing_out,
    char* err_buf,
    size_t err_cap
);

int32_t bb_coreml_compute_plan_audit(
    const char* mlmodelc_path,
    const char* fn_name,
    int32_t compute_units,
    BbCmlPlanSummary* out_summary,
    char* err_buf,
    size_t err_cap
);

int32_t bb_apple_thermal_state(void);

int32_t bb_apple_phys_footprint_kb(uint64_t* out_kb);

void bb_apple_os_log(const char* msg);

int32_t bb_coreml_ane_available(void);

#ifdef __cplusplus
}
#endif

#endif /* BELLBIRD_COREML_BRIDGE_H */
