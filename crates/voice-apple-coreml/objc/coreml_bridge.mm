#import "coreml_bridge.h"

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#import <TargetConditionals.h>
#import <dispatch/dispatch.h>
#import <mach/mach.h>
#import <os/log.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>

@interface BbCmlPlanAuditResult : NSObject
@property(nonatomic, assign) BOOL done;
@property(nonatomic, assign) BOOL ok;
@property(nonatomic, assign) BbCmlPlanSummary summary;
@property(nonatomic, copy, nullable) NSString* errorMessage;
@end

@implementation BbCmlPlanAuditResult
@end

static void write_err(char* buf, size_t cap, NSString* msg) {
    if (!buf || cap == 0) return;
    const char* utf8 = msg ? [msg UTF8String] : "unknown CoreML error";
    if (!utf8) utf8 = "unknown CoreML error";
    std::snprintf(buf, cap, "%s", utf8);
}

static bool valid_dtype(int32_t dtype) {
    return dtype == BB_CML_DTYPE_F32 || dtype == BB_CML_DTYPE_F16;
}

static size_t elem_size_for_dtype(int32_t dtype) {
    return (dtype == BB_CML_DTYPE_F16) ? sizeof(uint16_t) : sizeof(float);
}

static MLMultiArrayDataType ml_dtype_for(int32_t dtype) {
    return (dtype == BB_CML_DTYPE_F16) ? MLMultiArrayDataTypeFloat16 : MLMultiArrayDataTypeFloat32;
}

static bool configure_model(
    int32_t compute_units,
    const char* fn_name,
    MLModelConfiguration** out_cfg,
    char* err_buf,
    size_t err_cap
) {
    MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
    if (compute_units == BB_CML_CU_CPU_AND_GPU) {
        cfg.computeUnits = MLComputeUnitsCPUAndGPU;
    } else if (compute_units == BB_CML_CU_CPU_AND_NE) {
        cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    } else {
        write_err(err_buf, err_cap, @"unsupported compute_units (MLComputeUnitsAll is forbidden)");
        return false;
    }
    if (fn_name && fn_name[0] != '\0') {
        if (@available(macOS 15.0, iOS 18.0, *)) {
            NSString* fnStr = [NSString stringWithUTF8String:fn_name];
            if (!fnStr) {
                write_err(err_buf, err_cap, @"non-UTF8 function name");
                return false;
            }
            cfg.functionName = fnStr;
        } else {
            write_err(err_buf, err_cap, @"CoreML multi-function models require macOS 15+ / iOS 18+");
            return false;
        }
    }
    *out_cfg = cfg;
    return true;
}

static bool copy_strided_nd(
    const uint8_t* src,
    size_t src_bytes,
    uint8_t* dst,
    size_t elem_size,
    uint32_t rank,
    const uint32_t* dims,
    const int64_t* src_strides_elems
) {
    if (rank == 0 || rank > 4) return false;
    int64_t expected_stride = 1;
    bool contiguous = true;
    for (int i = static_cast<int>(rank) - 1; i >= 0; --i) {
        if (src_strides_elems[i] != expected_stride) {
            contiguous = false;
            break;
        }
        if (dims[i] == 0) return false;
        if (expected_stride > std::numeric_limits<int64_t>::max() / static_cast<int64_t>(dims[i])) {
            return false;
        }
        expected_stride *= static_cast<int64_t>(dims[i]);
    }
    if (contiguous) {
        const size_t nbytes = static_cast<size_t>(expected_stride) * elem_size;
        if (nbytes > src_bytes) return false;
        std::memcpy(dst, src, nbytes);
        return true;
    }

    uint32_t d[4] = {1, 1, 1, 1};
    int64_t st[4] = {0, 0, 0, 0};
    const uint32_t pad = 4 - rank;
    for (uint32_t i = 0; i < rank; ++i) {
        if (dims[i] == 0 || src_strides_elems[i] < 0) return false;
        d[pad + i] = dims[i];
        st[pad + i] = src_strides_elems[i];
    }

    const size_t src_elems = src_bytes / elem_size;
    const size_t inner_row_bytes = static_cast<size_t>(d[3]) * elem_size;
    const bool inner_unit = (st[3] == 1);
    uint8_t* out = dst;
    for (uint32_t i0 = 0; i0 < d[0]; ++i0) {
        const int64_t o0 = static_cast<int64_t>(i0) * st[0];
        for (uint32_t i1 = 0; i1 < d[1]; ++i1) {
            const int64_t o1 = o0 + static_cast<int64_t>(i1) * st[1];
            for (uint32_t i2 = 0; i2 < d[2]; ++i2) {
                const int64_t o2 = o1 + static_cast<int64_t>(i2) * st[2];
                if (inner_unit) {
                    const size_t start = static_cast<size_t>(o2);
                    if (start > src_elems || static_cast<size_t>(d[3]) > src_elems - start) {
                        return false;
                    }
                    std::memcpy(out, src + start * elem_size, inner_row_bytes);
                    out += inner_row_bytes;
                } else {
                    for (uint32_t i3 = 0; i3 < d[3]; ++i3) {
                        const size_t off = static_cast<size_t>(o2 + static_cast<int64_t>(i3) * st[3]);
                        if (off >= src_elems) return false;
                        std::memcpy(out, src + off * elem_size, elem_size);
                        out += elem_size;
                    }
                }
            }
        }
    }
    return true;
}

extern "C" {

void* bb_coreml_open(
    const char* mlmodelc_path,
    const char* fn_name,
    int32_t compute_units,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!mlmodelc_path || mlmodelc_path[0] == '\0') {
            write_err(err_buf, err_cap, @"empty mlmodelc path");
            return nullptr;
        }
        NSString* pathStr = [NSString stringWithUTF8String:mlmodelc_path];
        if (!pathStr) {
            write_err(err_buf, err_cap, @"non-UTF8 mlmodelc path");
            return nullptr;
        }
        MLModelConfiguration* cfg = nil;
        if (!configure_model(compute_units, fn_name, &cfg, err_buf, err_cap)) {
            return nullptr;
        }
        NSURL* url = [NSURL fileURLWithPath:pathStr];
        NSError* err = nil;
        MLModel* model = [MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
        if (!model || err != nil) {
            write_err(err_buf, err_cap, err ? [err localizedDescription] : @"failed to load MLModel");
            return nullptr;
        }
        return (__bridge_retained void*)model;
    }
}

void bb_coreml_close(void* handle) {
    if (!handle) return;
    @autoreleasepool {
        MLModel* model = (__bridge_transfer MLModel*)handle;
        (void)model;
    }
}

int32_t bb_coreml_predict(
    void* handle,
    const BbCmlTensorIn* ins,
    size_t n_ins,
    BbCmlTensorOut* outs,
    size_t n_outs,
    BbCmlPredictTiming* timing_out,
    char* err_buf,
    size_t err_cap
) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    if (!handle) {
        write_err(err_buf, err_cap, @"null MLModel handle");
        return -1;
    }
    if ((n_ins > 0 && !ins) || (n_outs > 0 && !outs)) {
        write_err(err_buf, err_cap, @"null tensor array pointer");
        return -1;
    }
    @autoreleasepool {
        MLModel* model = (__bridge MLModel*)handle;
        NSMutableDictionary<NSString*, MLFeatureValue*>* inDict =
            [NSMutableDictionary dictionaryWithCapacity:n_ins];

        for (size_t i = 0; i < n_ins; ++i) {
            const BbCmlTensorIn& t = ins[i];
            if (!t.name || !t.data || t.rank == 0 || t.rank > 4 || !valid_dtype(t.dtype)) {
                write_err(err_buf, err_cap, @"invalid input tensor descriptor");
                return -2;
            }
            size_t st = 1;
            size_t st_vals[4] = {1, 1, 1, 1};
            for (int d = static_cast<int>(t.rank) - 1; d >= 0; --d) {
                if (t.dims[d] == 0 || st > std::numeric_limits<size_t>::max() / static_cast<size_t>(t.dims[d])) {
                    write_err(err_buf, err_cap, @"input tensor shape overflow or zero dim");
                    return -2;
                }
                st_vals[d] = st;
                st *= static_cast<size_t>(t.dims[d]);
            }
            if (st != t.numel) {
                write_err(err_buf, err_cap, @"input tensor numel mismatch");
                return -2;
            }
            NSMutableArray<NSNumber*>* shape = [NSMutableArray arrayWithCapacity:t.rank];
            NSMutableArray<NSNumber*>* strides = [NSMutableArray arrayWithCapacity:t.rank];
            for (uint32_t d = 0; d < t.rank; ++d) {
                [shape addObject:@(t.dims[d])];
                [strides addObject:@(st_vals[d])];
            }
            // MLMultiArray has no `const void*` initializer; input buffers are strictly read-only
            // during predictionFromFeatures: and never mutated by CoreML.
            NSError* arrErr = nil;
            MLMultiArray* arr = [[MLMultiArray alloc] initWithDataPointer:const_cast<void*>(t.data)
                                                                    shape:shape
                                                                 dataType:ml_dtype_for(t.dtype)
                                                                  strides:strides
                                                              deallocator:nil
                                                                    error:&arrErr];
            if (!arr || arrErr != nil) {
                write_err(err_buf, err_cap, arrErr ? [arrErr localizedDescription] : @"input MLMultiArray init failed");
                return -3;
            }
            NSString* key = [NSString stringWithUTF8String:t.name];
            if (!key) {
                write_err(err_buf, err_cap, @"non-UTF8 input tensor name");
                return -2;
            }
            inDict[key] = [MLFeatureValue featureValueWithMultiArray:arr];
        }

        NSError* provErr = nil;
        MLDictionaryFeatureProvider* provider =
            [[MLDictionaryFeatureProvider alloc] initWithDictionary:inDict error:&provErr];
        if (!provider || provErr != nil) {
            write_err(err_buf, err_cap, provErr ? [provErr localizedDescription] : @"feature provider init failed");
            return -4;
        }

        const auto t1 = Clock::now();
        NSError* predErr = nil;
        id<MLFeatureProvider> result = [model predictionFromFeatures:provider error:&predErr];
        const auto t2 = Clock::now();
        if (!result || predErr != nil) {
            write_err(err_buf, err_cap, predErr ? [predErr localizedDescription] : @"CoreML prediction failed");
            return -5;
        }

        for (size_t i = 0; i < n_outs; ++i) {
            BbCmlTensorOut& t = outs[i];
            if (!t.name || !t.data || t.rank == 0 || t.rank > 4 || !valid_dtype(t.dtype)) {
                write_err(err_buf, err_cap, @"invalid output tensor descriptor");
                return -6;
            }
            NSString* key = [NSString stringWithUTF8String:t.name];
            if (!key) {
                write_err(err_buf, err_cap, @"non-UTF8 output tensor name");
                return -6;
            }
            MLFeatureValue* val = [result featureValueForName:key];
            if (!val || val.type != MLFeatureTypeMultiArray || !val.multiArrayValue) {
                write_err(err_buf, err_cap,
                          [NSString stringWithFormat:@"missing MultiArray output `%@`", key]);
                return -7;
            }
            MLMultiArray* outArr = val.multiArrayValue;
            const MLMultiArrayDataType expectedDt = ml_dtype_for(t.dtype);
            if (outArr.dataType != expectedDt) {
                write_err(err_buf, err_cap,
                          [NSString stringWithFormat:@"output `%@` dtype mismatch (got %ld, expected %ld)",
                                    key, (long)outArr.dataType, (long)expectedDt]);
                return -8;
            }
            if (outArr.shape.count != t.rank || outArr.strides.count != t.rank) {
                write_err(err_buf, err_cap,
                          [NSString stringWithFormat:@"output `%@` rank/strides mismatch (shape=%lu, strides=%lu, expected %u)",
                                    key, (unsigned long)outArr.shape.count, (unsigned long)outArr.strides.count, t.rank]);
                return -9;
            }
            int64_t src_strides[4] = {0, 0, 0, 0};
            size_t total = 1;
            for (uint32_t d = 0; d < t.rank; ++d) {
                uint32_t got_dim = [outArr.shape[d] unsignedIntValue];
                if (got_dim != t.dims[d] || got_dim == 0) {
                    write_err(err_buf, err_cap,
                              [NSString stringWithFormat:@"output `%@` dim[%u] mismatch (got %u, expected %u)",
                                        key, d, got_dim, t.dims[d]]);
                    return -10;
                }
                src_strides[d] = [outArr.strides[d] longLongValue];
                total *= static_cast<size_t>(got_dim);
            }
            if (total != t.numel) {
                write_err(err_buf, err_cap, @"output tensor numel mismatch");
                return -11;
            }
            const size_t es = elem_size_for_dtype(t.dtype);
            const uint32_t* dims_ptr = t.dims;
            const int64_t* strides_ptr = src_strides;
            uint8_t* dst_ptr = static_cast<uint8_t*>(t.data);
            const uint32_t rank_val = t.rank;
            __block bool ok = false;
            if (@available(macOS 12.3, iOS 15.4, *)) {
                [outArr getBytesWithHandler:^(const void* bytes, NSInteger size) {
                    if (size >= 0 && bytes) {
                        ok = copy_strided_nd(
                            static_cast<const uint8_t*>(bytes),
                            static_cast<size_t>(size),
                            dst_ptr,
                            es,
                            rank_val,
                            dims_ptr,
                            strides_ptr
                        );
                    }
                }];
            } else {
                const size_t avail = static_cast<size_t>(outArr.count) * es;
                ok = copy_strided_nd(
                    static_cast<const uint8_t*>(outArr.dataPointer),
                    avail,
                    dst_ptr,
                    es,
                    rank_val,
                    dims_ptr,
                    strides_ptr
                );
            }
            if (!ok) {
                write_err(err_buf, err_cap, @"failed strided output copy");
                return -12;
            }
        }
        const auto t3 = Clock::now();
        if (timing_out) {
            timing_out->setup_us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
            timing_out->exec_us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1).count());
            timing_out->copy_us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(t3 - t2).count());
        }
        return 0;
    }
}

int32_t bb_coreml_compute_plan_audit(
    const char* mlmodelc_path,
    const char* fn_name,
    int32_t compute_units,
    BbCmlPlanSummary* out_summary,
    char* err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!mlmodelc_path || mlmodelc_path[0] == '\0' || !out_summary) {
            write_err(err_buf, err_cap, @"invalid arguments to compute plan audit");
            return -1;
        }
        std::memset(out_summary, 0, sizeof(*out_summary));
        if (@available(macOS 14.4, iOS 17.4, *)) {
            NSString* pathStr = [NSString stringWithUTF8String:mlmodelc_path];
            if (!pathStr) {
                write_err(err_buf, err_cap, @"non-UTF8 mlmodelc path");
                return -1;
            }
            MLModelConfiguration* cfg = nil;
            if (!configure_model(compute_units, fn_name, &cfg, err_buf, err_cap)) {
                return -2;
            }
            NSURL* url = [NSURL fileURLWithPath:pathStr];
            const BOOL explicitFn = (fn_name && fn_name[0] != '\0');
            NSString* targetFn = explicitFn ? [NSString stringWithUTF8String:fn_name] : @"main";
            if (!targetFn) {
                write_err(err_buf, err_cap, @"non-UTF8 function name");
                return -2;
            }

            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            BbCmlPlanAuditResult* holder = [[BbCmlPlanAuditResult alloc] init];
            [MLComputePlan loadContentsOfURL:url
                               configuration:cfg
                           completionHandler:^(MLComputePlan* _Nullable plan, NSError* _Nullable error) {
                if (!plan || error != nil) {
                    holder.errorMessage = error ? [error localizedDescription] : @"MLComputePlan load failed";
                    holder.ok = NO;
                    holder.done = YES;
                    dispatch_semaphore_signal(sem);
                    return;
                }
                BbCmlPlanSummary summary = {};
                double total_weight = 0.0;
                double ane_weight = 0.0;
                MLModelStructure* structure = plan.modelStructure;
                if (structure.program != nil) {
                    MLModelStructureProgramFunction* fn = structure.program.functions[targetFn];
                    if (!fn && explicitFn) {
                        holder.errorMessage = [NSString stringWithFormat:
                            @"requested function `%@` not found in CoreML MLProgram", targetFn];
                        holder.ok = NO;
                        holder.done = YES;
                        dispatch_semaphore_signal(sem);
                        return;
                    }
                    if (!fn) {
                        fn = structure.program.functions[@"main"];
                    }
                    if (!fn) {
                        fn = structure.program.functions.allValues.firstObject;
                    }
                    if (fn != nil && fn.block != nil) {
                        for (MLModelStructureProgramOperation* op in fn.block.operations) {
                            MLComputePlanDeviceUsage* usage = [plan computeDeviceUsageForMLProgramOperation:op];
                            MLComputePlanCost* cost = [plan estimatedCostOfMLProgramOperation:op];
                            const double w = cost ? cost.weight : 0.0;
                            summary.total_ops += 1;
                            total_weight += w;
                            id<MLComputeDeviceProtocol> dev = usage.preferredComputeDevice;
                            if ([dev isKindOfClass:[MLNeuralEngineComputeDevice class]]) {
                                summary.ane_ops += 1;
                                ane_weight += w;
                            } else if ([dev isKindOfClass:[MLGPUComputeDevice class]]) {
                                summary.gpu_ops += 1;
                            } else if ([dev isKindOfClass:[MLCPUComputeDevice class]]) {
                                summary.cpu_ops += 1;
                            } else {
                                summary.other_ops += 1;
                            }
                        }
                    }
                } else if (structure.neuralNetwork != nil) {
                    if (explicitFn) {
                        holder.errorMessage = [NSString stringWithFormat:
                            @"requested function `%@` is unsupported for NeuralNetwork models", targetFn];
                        holder.ok = NO;
                        holder.done = YES;
                        dispatch_semaphore_signal(sem);
                        return;
                    }
                    for (MLModelStructureNeuralNetworkLayer* layer in structure.neuralNetwork.layers) {
                        MLComputePlanDeviceUsage* usage = [plan computeDeviceUsageForNeuralNetworkLayer:layer];
                        summary.total_ops += 1;
                        id<MLComputeDeviceProtocol> dev = usage.preferredComputeDevice;
                        if ([dev isKindOfClass:[MLNeuralEngineComputeDevice class]]) {
                            summary.ane_ops += 1;
                        } else if ([dev isKindOfClass:[MLGPUComputeDevice class]]) {
                            summary.gpu_ops += 1;
                        } else if ([dev isKindOfClass:[MLCPUComputeDevice class]]) {
                            summary.cpu_ops += 1;
                        } else {
                            summary.other_ops += 1;
                        }
                    }
                }
                if (summary.total_ops == 0) {
                    holder.errorMessage = @"MLComputePlan contains zero operations";
                    holder.ok = NO;
                    holder.done = YES;
                    dispatch_semaphore_signal(sem);
                    return;
                }
                if (total_weight > 0.0) {
                    summary.ane_cost_fraction = ane_weight / total_weight;
                    summary.used_cost_weights = 1;
                } else {
                    summary.ane_cost_fraction =
                        static_cast<double>(summary.ane_ops) / static_cast<double>(summary.total_ops);
                    summary.used_cost_weights = 0;
                }
                holder.summary = summary;
                holder.ok = YES;
                holder.done = YES;
                dispatch_semaphore_signal(sem);
            }];

            const dispatch_time_t timeout = dispatch_time(DISPATCH_TIME_NOW, 60LL * NSEC_PER_SEC);
            if (dispatch_semaphore_wait(sem, timeout) != 0) {
                write_err(err_buf, err_cap, @"MLComputePlan audit timed out");
                return -3;
            }
            if (!holder.ok) {
                write_err(err_buf, err_cap, holder.errorMessage ?: @"MLComputePlan audit failed");
                return -4;
            }
            *out_summary = holder.summary;
            return 0;
        } else {
            write_err(err_buf, err_cap, @"MLComputePlan requires macOS 14.4+ / iOS 17.4+");
            return -5;
        }
    }
}

int32_t bb_apple_thermal_state(void) {
    @autoreleasepool {
        return static_cast<int32_t>([[NSProcessInfo processInfo] thermalState]);
    }
}

int32_t bb_apple_phys_footprint_kb(uint64_t* out_kb) {
    if (!out_kb) {
        return -1;
    }
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    const kern_return_t kr = task_info(
        mach_task_self(),
        TASK_VM_INFO,
        reinterpret_cast<task_info_t>(&info),
        &count
    );
    if (kr != KERN_SUCCESS) {
        return -1;
    }
    *out_kb = static_cast<uint64_t>(info.phys_footprint / 1024);
    return 0;
}

void bb_apple_os_log(const char* msg) {
    static os_log_t s_log = nullptr;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        s_log = os_log_create("io.bellbird.tts", "BellbirdPerf");
    });
    if (msg && msg[0] != '\0') {
        os_log_with_type(s_log, OS_LOG_TYPE_INFO, "%{public}s", msg);
    }
}

int32_t bb_coreml_ane_available(void) {
#if TARGET_OS_SIMULATOR
    return 0;
#else
    @autoreleasepool {
        if (@available(macOS 15.0, iOS 18.0, *)) {
            NSArray<id<MLComputeDeviceProtocol>>* devices = [MLModel availableComputeDevices];
            for (id<MLComputeDeviceProtocol> dev in devices) {
                if ([dev isKindOfClass:[MLNeuralEngineComputeDevice class]]) {
                    return 1;
                }
            }
            return 0;
        }
        return 0;
    }
#endif
}

} // extern "C"
