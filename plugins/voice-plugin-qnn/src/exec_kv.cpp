// ExecMode::KvStateful executor (B1 decode, chunked prefill, and optional B4 batched decode).

#include "plugin_internal.h"

namespace voice_qnn_plugin {

namespace {

struct LmIoBindingTarget {
    voice_qnn::FloatBuf*              x_in_buf = nullptr;
    voice_qnn::FloatBuf*              x_out_buf = nullptr;
    voice_qnn::FloatBuf*              mask_buf = nullptr;
    voice_qnn::FloatBuf*              cos_buf = nullptr;
    voice_qnn::FloatBuf*              sin_buf = nullptr;
    std::vector<voice_qnn::FloatBuf>* k_in_bufs = nullptr;
    std::vector<voice_qnn::FloatBuf>* v_in_bufs = nullptr;
    std::vector<voice_qnn::FloatBuf>* k_out_bufs = nullptr;
    std::vector<voice_qnn::FloatBuf>* v_out_bufs = nullptr;
    std::vector<std::string>*         in_name_strs = nullptr;
    std::vector<const char*>*         in_names = nullptr;
    std::vector<Ort::Value>*          in_tensors = nullptr;
    std::vector<std::string>*         out_name_strs = nullptr;
    std::vector<const char*>*         out_names = nullptr;
    std::vector<Ort::Value>*          out_tensors = nullptr;
};

// Bind pre-allocated buffers to Ort::Value tensors using I/O descriptors
// already reflected and validated by `voice_qnn::infer_kv_spec`.
bool bind_kv_session_io(
    const std::vector<voice_qnn::TensorDesc>& in_descs,
    const std::vector<voice_qnn::TensorDesc>& out_descs,
    const OrtMemoryInfo*                      mem_info,
    const std::string&                        sg,
    const char*                               label,
    const voice_qnn::KvSpec&                  spec,
    const LmIoBindingTarget&                  target,
    std::string*                              err_out
) {
    const uint32_t layers = spec.layers;
    const bool has_rope = spec.has_rope;

    const std::array<int64_t, 3> shape_x{
        static_cast<int64_t>(spec.batch),
        static_cast<int64_t>(spec.seq_len),
        static_cast<int64_t>(spec.hidden_dim)};
    const std::array<int64_t, 4> shape_mask{
        static_cast<int64_t>(spec.batch),
        1,
        static_cast<int64_t>(spec.seq_len),
        static_cast<int64_t>(spec.max_seq + spec.seq_len)};
    const std::array<int64_t, 4> shape_rope{
        static_cast<int64_t>(spec.batch),
        1,
        static_cast<int64_t>(spec.seq_len),
        static_cast<int64_t>(spec.head_dim)};
    const std::array<int64_t, 4> shape_kv_in{
        static_cast<int64_t>(spec.batch),
        static_cast<int64_t>(spec.kv_heads),
        static_cast<int64_t>(spec.max_seq),
        static_cast<int64_t>(spec.head_dim)};
    const std::array<int64_t, 4> shape_kv_out{
        static_cast<int64_t>(spec.batch),
        static_cast<int64_t>(spec.kv_heads),
        static_cast<int64_t>(spec.seq_len),
        static_cast<int64_t>(spec.head_dim)};

    target.in_tensors->clear();
    target.in_names->clear();
    target.in_name_strs->clear();
    target.out_tensors->clear();
    target.out_names->clear();
    target.out_name_strs->clear();

    target.in_name_strs->reserve(in_descs.size());
    target.in_tensors->reserve(in_descs.size());
    for (const auto& desc : in_descs) {
        const std::string& name = desc.name;
        float* ptr = nullptr;
        const int64_t* dims_ptr = nullptr;
        size_t rank = 0;
        size_t len = 0;
        uint32_t li = 0u;

        if (name == "x_in") {
            ptr = target.x_in_buf->data();
            len = target.x_in_buf->size();
            dims_ptr = shape_x.data();
            rank = shape_x.size();
        } else if (name == "attn_mask") {
            ptr = target.mask_buf->data();
            len = target.mask_buf->size();
            dims_ptr = shape_mask.data();
            rank = shape_mask.size();
        } else if (has_rope && name == "cos_t") {
            ptr = target.cos_buf->data();
            len = target.cos_buf->size();
            dims_ptr = shape_rope.data();
            rank = shape_rope.size();
        } else if (has_rope && name == "sin_t") {
            ptr = target.sin_buf->data();
            len = target.sin_buf->size();
            dims_ptr = shape_rope.data();
            rank = shape_rope.size();
        } else if (voice_qnn::parse_layer_index(name, "k_in_", layers, &li)) {
            ptr = (*target.k_in_bufs)[li].data();
            len = (*target.k_in_bufs)[li].size();
            dims_ptr = shape_kv_in.data();
            rank = shape_kv_in.size();
        } else if (voice_qnn::parse_layer_index(name, "v_in_", layers, &li)) {
            ptr = (*target.v_in_bufs)[li].data();
            len = (*target.v_in_bufs)[li].size();
            dims_ptr = shape_kv_in.data();
            rank = shape_kv_in.size();
        }

        if (ptr == nullptr ||
            !voice_qnn::validate_tensor_spec(
                desc.is_tensor, desc.is_float32, desc.shape, dims_ptr, rank, len)) {
            if (err_out != nullptr) {
                *err_out = "voice_accel_open_v3(" + sg + "): failed binding " + label +
                           " input '" + name + "'";
            }
            return false;
        }
        target.in_name_strs->push_back(name);
        target.in_tensors->push_back(Ort::Value::CreateTensor<float>(
            mem_info, ptr, len, dims_ptr, rank));
    }
    target.in_names->reserve(in_descs.size());
    for (const auto& s : *target.in_name_strs) {
        target.in_names->push_back(s.c_str());
    }

    target.out_name_strs->reserve(out_descs.size());
    target.out_tensors->reserve(out_descs.size());
    for (const auto& desc : out_descs) {
        const std::string& name = desc.name;
        float* ptr = nullptr;
        const int64_t* dims_ptr = nullptr;
        size_t rank = 0;
        size_t len = 0;
        uint32_t li = 0u;

        if (name == "x_out") {
            ptr = target.x_out_buf->data();
            len = target.x_out_buf->size();
            dims_ptr = shape_x.data();
            rank = shape_x.size();
        } else if (voice_qnn::parse_layer_index(name, "k_out_", layers, &li)) {
            ptr = (*target.k_out_bufs)[li].data();
            len = (*target.k_out_bufs)[li].size();
            dims_ptr = shape_kv_out.data();
            rank = shape_kv_out.size();
        } else if (voice_qnn::parse_layer_index(name, "v_out_", layers, &li)) {
            ptr = (*target.v_out_bufs)[li].data();
            len = (*target.v_out_bufs)[li].size();
            dims_ptr = shape_kv_out.data();
            rank = shape_kv_out.size();
        }

        if (ptr == nullptr ||
            !voice_qnn::validate_tensor_spec(
                desc.is_tensor, desc.is_float32, desc.shape, dims_ptr, rank, len)) {
            if (err_out != nullptr) {
                *err_out = "voice_accel_open_v3(" + sg + "): failed binding " + label +
                           " output '" + name + "'";
            }
            return false;
        }
        target.out_name_strs->push_back(name);
        target.out_tensors->push_back(Ort::Value::CreateTensor<float>(
            mem_info, ptr, len, dims_ptr, rank));
    }
    target.out_names->reserve(out_descs.size());
    for (const auto& s : *target.out_name_strs) {
        target.out_names->push_back(s.c_str());
    }

    return true;
}

}  // namespace

int32_t init_kv_executor(
    QnnPluginHandle*                          h,
    const std::vector<voice_qnn::TensorDesc>& in_descs,
    const std::vector<voice_qnn::TensorDesc>& out_descs,
    std::unique_ptr<Ort::Session>             pending_b4_session,
    bool                                      is_precompiled,
    size_t                                    manifest_lm_max_seq,
    bool                                      htp_shared_enabled,
    std::string*                              err_out
) {
    h->aux_session.reset();
    const std::string& sg = h->subgraph_id;

    auto kv = std::make_unique<KvState>();
    std::string kv_err;
    if (!voice_qnn::infer_kv_spec(
            in_descs, out_descs, /*expected_batch=*/1u, kMinLmMaxSeq, kMaxLmMaxSeq,
            &kv->spec, &kv_err)) {
        if (err_out) *err_out = "voice_accel_open_v3(" + sg + "): " + kv_err;
        return VOICE_ACCEL_ERR_INVALID;
    }
    if (kv->spec.seq_len != 1u) {
        if (err_out) {
            *err_out = "voice_accel_open_v3(" + sg + "): primary KV session must have seq_len=1 (got " +
                       std::to_string(kv->spec.seq_len) + ")";
        }
        return VOICE_ACCEL_ERR_INVALID;
    }
    if (manifest_lm_max_seq != 0u && kv->spec.max_seq != manifest_lm_max_seq) {
        if (err_out) {
            *err_out = "voice_accel_open_v3(" + sg + "): graph k_in_0 static KV max_seq=" +
                       std::to_string(kv->spec.max_seq) +
                       " conflicts with manifest compile_options.lm_max_seq=" +
                       std::to_string(manifest_lm_max_seq);
        }
        return VOICE_ACCEL_ERR_INVALID;
    }
    if (is_precompiled && manifest_lm_max_seq == 0u && kv->spec.max_seq < kDefaultLmMaxSeq) {
        if (err_out) {
            *err_out = "voice_accel_open_v3(" + sg + "): legacy manifest graph k_in_0 static KV max_seq=" +
                       std::to_string(kv->spec.max_seq) + " < default " +
                       std::to_string(kDefaultLmMaxSeq);
        }
        return VOICE_ACCEL_ERR_INVALID;
    }

    const uint32_t L = kv->spec.layers;
    const bool has_rope = kv->spec.has_rope;
    const size_t H = kv->spec.hidden_dim;
    const size_t KV = kv->spec.kv_heads;
    const size_t HD = kv->spec.head_dim;
    const size_t detected_max_seq = kv->spec.max_seq;
    const size_t kv_in_elems = KV * detected_max_seq * HD;
    const size_t kv_out_elems = KV * 1u * HD;

    try_init_htp_shared(*h->session, htp_shared_enabled, sg.c_str(), "primary",
                        &kv->shared_mem_info, &kv->shared_alloc, /*allow_input_probe=*/true);

    auto clear_m1_bufs = [&]() {
        kv->k_in_bufs.clear();
        kv->v_in_bufs.clear();
        kv->k_out_bufs.clear();
        kv->v_out_bufs.clear();
        kv->x_in_buf.clear();
        kv->x_out_buf.clear();
        kv->mask_buf.clear();
        kv->cos_buf.clear();
        kv->sin_buf.clear();
    };
    auto alloc_m1_bufs = [&](OrtAllocator* alloc_ptr) -> bool {
        const auto ops = make_ort_float_alloc_ops(alloc_ptr);
        const bool use_shared = ops.valid();
        auto alloc_one = [&](voice_qnn::FloatBuf& buf, size_t count, float fill) -> bool {
            if (use_shared) return buf.try_assign_shared(ops, count, fill);
            buf.assign_cpu(count, fill);
            return true;
        };
        clear_m1_bufs();
        if (!alloc_one(kv->x_in_buf, H, 0.0f) ||
            !alloc_one(kv->x_out_buf, H, 0.0f) ||
            !alloc_one(kv->mask_buf, detected_max_seq + 1u, kLmMaskNeg)) {
            return false;
        }
        kv->mask_buf[detected_max_seq] = 0.0f;
        if (has_rope) {
            if (!alloc_one(kv->cos_buf, HD, 0.0f) ||
                !alloc_one(kv->sin_buf, HD, 0.0f)) {
                return false;
            }
        }
        kv->k_in_bufs.resize(L);
        kv->v_in_bufs.resize(L);
        kv->k_out_bufs.resize(L);
        kv->v_out_bufs.resize(L);
        for (uint32_t li = 0; li < L; ++li) {
            if (!alloc_one(kv->k_in_bufs[li], kv_in_elems, 0.0f) ||
                !alloc_one(kv->v_in_bufs[li], kv_in_elems, 0.0f) ||
                !alloc_one(kv->k_out_bufs[li], kv_out_elems, 0.0f) ||
                !alloc_one(kv->v_out_bufs[li], kv_out_elems, 0.0f)) {
                return false;
            }
        }
        return true;
    };

    if (kv->shared_alloc != nullptr && kv->shared_mem_info != nullptr) {
        if (alloc_m1_bufs(kv->shared_alloc)) {
            kv->uses_shared = true;
        } else {
            VOICE_QNN_LOGW("%s: QnnHtpShared LM buffer allocation failed; falling back to CPU buffers",
                           sg.c_str());
            alloc_m1_bufs(nullptr);
            release_htp_shared(kv->shared_mem_info, kv->shared_alloc);
        }
    } else {
        alloc_m1_bufs(nullptr);
    }
    const OrtMemoryInfo* lm_mem_info =
        kv->uses_shared ? kv->shared_mem_info : static_cast<const OrtMemoryInfo*>(h->mem_info);

    LmIoBindingTarget m1_target{};
    m1_target.x_in_buf = &kv->x_in_buf;
    m1_target.x_out_buf = &kv->x_out_buf;
    m1_target.mask_buf = &kv->mask_buf;
    m1_target.cos_buf = &kv->cos_buf;
    m1_target.sin_buf = &kv->sin_buf;
    m1_target.k_in_bufs = &kv->k_in_bufs;
    m1_target.v_in_bufs = &kv->v_in_bufs;
    m1_target.k_out_bufs = &kv->k_out_bufs;
    m1_target.v_out_bufs = &kv->v_out_bufs;
    m1_target.in_name_strs = &kv->in_name_strs;
    m1_target.in_names = &kv->in_names;
    m1_target.in_tensors = &kv->in_tensors;
    m1_target.out_name_strs = &kv->out_name_strs;
    m1_target.out_names = &kv->out_names;
    m1_target.out_tensors = &kv->out_tensors;

    std::string bind_err;
    if (!bind_kv_session_io(in_descs, out_descs, lm_mem_info, sg, "LM", kv->spec, m1_target, &bind_err)) {
        if (err_out) *err_out = std::move(bind_err);
        return VOICE_ACCEL_ERR_INVALID;
    }

    if (pending_b4_session != nullptr) {
        try {
            std::vector<voice_qnn::TensorDesc> b4_in_descs;
            std::vector<voice_qnn::TensorDesc> b4_out_descs;
            reflect_session_io(*pending_b4_session, &b4_in_descs, &b4_out_descs);
            voice_qnn::KvSpec b4_spec;
            std::string b4_err;
            if (!voice_qnn::infer_kv_spec(
                    b4_in_descs, b4_out_descs, /*expected_batch=*/4u, kMinLmMaxSeq,
                    kMaxLmMaxSeq, &b4_spec, &b4_err) ||
                !voice_qnn::kv_sibling_compatible(
                    kv->spec, b4_spec, /*require_seq_gt_1=*/false, /*expected_batch=*/4u)) {
                VOICE_QNN_LOGW("%s: disabling incompatible B4 (%s)", sg.c_str(), b4_err.c_str());
                pending_b4_session.reset();
            } else {
                auto b = std::make_unique<BatchDecode>();
                b->session = std::move(pending_b4_session);
                b->last_perf_hint = h->initial_perf_hint;
                try_init_htp_shared(*b->session, htp_shared_enabled, sg.c_str(), "b4",
                                    &b->shared_mem_info, &b->shared_alloc, /*allow_input_probe=*/true);

                auto clear_b4_bufs = [&]() {
                    b->lm_k_in_bufs.clear();
                    b->lm_v_in_bufs.clear();
                    b->lm_k_out_bufs.clear();
                    b->lm_v_out_bufs.clear();
                    b->lm_x_in_buf.clear();
                    b->lm_x_out_buf.clear();
                    b->lm_mask_buf.clear();
                    b->lm_cos_buf.clear();
                    b->lm_sin_buf.clear();
                };
                auto alloc_b4_bufs = [&](OrtAllocator* alloc_ptr) -> bool {
                    const auto ops = make_ort_float_alloc_ops(alloc_ptr);
                    const bool use_shared = ops.valid();
                    auto alloc_one = [&](voice_qnn::FloatBuf& buf, size_t count) -> bool {
                        if (use_shared) return buf.try_assign_shared(ops, count, 0.0f);
                        buf.assign_cpu(count, 0.0f);
                        return true;
                    };
                    clear_b4_bufs();
                    if (!alloc_one(b->lm_x_in_buf, 4u * H) ||
                        !alloc_one(b->lm_x_out_buf, 4u * H) ||
                        !alloc_one(b->lm_mask_buf, 4u * (detected_max_seq + 1u))) {
                        return false;
                    }
                    if (has_rope) {
                        if (!alloc_one(b->lm_cos_buf, 4u * HD) ||
                            !alloc_one(b->lm_sin_buf, 4u * HD)) {
                            return false;
                        }
                    }
                    b->lm_k_in_bufs.resize(L);
                    b->lm_v_in_bufs.resize(L);
                    b->lm_k_out_bufs.resize(L);
                    b->lm_v_out_bufs.resize(L);
                    for (uint32_t li = 0; li < L; ++li) {
                        if (!alloc_one(b->lm_k_in_bufs[li], 4u * kv_in_elems) ||
                            !alloc_one(b->lm_v_in_bufs[li], 4u * kv_in_elems) ||
                            !alloc_one(b->lm_k_out_bufs[li], 4u * kv_out_elems) ||
                            !alloc_one(b->lm_v_out_bufs[li], 4u * kv_out_elems)) {
                            return false;
                        }
                    }
                    return true;
                };
                if (b->shared_alloc != nullptr && b->shared_mem_info != nullptr) {
                    if (alloc_b4_bufs(b->shared_alloc)) {
                        b->uses_shared = true;
                    } else {
                        VOICE_QNN_LOGW("%s: QnnHtpShared B4 buffer allocation failed; falling back to CPU buffers for B4",
                                       sg.c_str());
                        alloc_b4_bufs(nullptr);
                        release_htp_shared(b->shared_mem_info, b->shared_alloc);
                    }
                } else {
                    alloc_b4_bufs(nullptr);
                }
                const OrtMemoryInfo* b4_mem_info =
                    b->uses_shared ? b->shared_mem_info : static_cast<const OrtMemoryInfo*>(h->mem_info);

                LmIoBindingTarget target{};
                target.x_in_buf = &b->lm_x_in_buf;
                target.x_out_buf = &b->lm_x_out_buf;
                target.mask_buf = &b->lm_mask_buf;
                target.cos_buf = &b->lm_cos_buf;
                target.sin_buf = &b->lm_sin_buf;
                target.k_in_bufs = &b->lm_k_in_bufs;
                target.v_in_bufs = &b->lm_v_in_bufs;
                target.k_out_bufs = &b->lm_k_out_bufs;
                target.v_out_bufs = &b->lm_v_out_bufs;
                target.in_name_strs = &b->lm_in_name_strs;
                target.in_names = &b->lm_in_names;
                target.in_tensors = &b->lm_in_tensors;
                target.out_name_strs = &b->lm_out_name_strs;
                target.out_names = &b->lm_out_names;
                target.out_tensors = &b->lm_out_tensors;

                if (!bind_kv_session_io(
                        b4_in_descs, b4_out_descs, b4_mem_info, sg, "B4", b4_spec,
                        target, &b4_err)) {
                    VOICE_QNN_LOGW("%s: disabling B4 (%s)", sg.c_str(), b4_err.c_str());
                } else {
                    kv->b4 = std::move(b);
                }
            }
        } catch (...) {
            VOICE_QNN_LOGW("%s: B4 buffer setup failed, keeping B1", sg.c_str());
            kv->b4.reset();
        }
    }

    h->state = std::move(kv);
    auto& kv_ref = *std::get<std::unique_ptr<KvState>>(h->state);

    // Bind optional weight-shared chunked prefill session directly to the SAME KV buffers.
    // Because pf16 shares `kv_ref.{k,v}_in_bufs` with M1, it MUST use the exact same memory domain.
    if (h->lm_pf16_session != nullptr) {
        try {
            std::vector<voice_qnn::TensorDesc> pf_in_descs;
            std::vector<voice_qnn::TensorDesc> pf_out_descs;
            reflect_session_io(*h->lm_pf16_session, &pf_in_descs, &pf_out_descs);
            voice_qnn::KvSpec pf_spec;
            std::string pf_err;
            if (!voice_qnn::infer_kv_spec(
                    pf_in_descs, pf_out_descs, /*expected_batch=*/1u, kMinLmMaxSeq,
                    kMaxLmMaxSeq, &pf_spec, &pf_err) ||
                !voice_qnn::kv_sibling_compatible(
                    kv_ref.spec, pf_spec, /*require_seq_gt_1=*/true, /*expected_batch=*/1u)) {
                VOICE_QNN_LOGW(
                    "voice_accel_open_v3(%s): incompatible prefill sibling (%s); continuing with m=1-only",
                    sg.c_str(), pf_err.c_str());
                clear_lm_pf16_state(h);
            } else {
                const size_t S = pf_spec.seq_len;
                const size_t pf_kv_out_elems = KV * S * HD;
                const auto pf_ops = kv_ref.uses_shared
                                        ? make_ort_float_alloc_ops(kv_ref.shared_alloc)
                                        : voice_qnn::FloatAllocOps{};
                auto alloc_pf_one = [&](voice_qnn::FloatBuf& buf, size_t count, float fill) -> bool {
                    if (kv_ref.uses_shared) return buf.try_assign_shared(pf_ops, count, fill);
                    buf.assign_cpu(count, fill);
                    return true;
                };

                kv_ref.prefill_chunk = S;
                bool pf_alloc_ok =
                    alloc_pf_one(kv_ref.pf16_x_in_buf, S * H, 0.0f) &&
                    alloc_pf_one(kv_ref.pf16_x_out_buf, S * H, 0.0f) &&
                    alloc_pf_one(kv_ref.pf16_mask_buf, S * (detected_max_seq + S), kLmMaskNeg);
                if (pf_alloc_ok && has_rope) {
                    pf_alloc_ok =
                        alloc_pf_one(kv_ref.pf16_cos_buf, S * HD, 1.0f) &&
                        alloc_pf_one(kv_ref.pf16_sin_buf, S * HD, 0.0f);
                }
                if (pf_alloc_ok) {
                    kv_ref.pf16_k_out_bufs.resize(L);
                    kv_ref.pf16_v_out_bufs.resize(L);
                    for (uint32_t li = 0; li < L; ++li) {
                        if (!alloc_pf_one(kv_ref.pf16_k_out_bufs[li], pf_kv_out_elems, 0.0f) ||
                            !alloc_pf_one(kv_ref.pf16_v_out_bufs[li], pf_kv_out_elems, 0.0f)) {
                            pf_alloc_ok = false;
                            break;
                        }
                    }
                }
                if (!pf_alloc_ok) {
                    VOICE_QNN_LOGW(
                        "voice_accel_open_v3(%s): QnnHtpShared prefill buffer allocation failed; continuing with m=1-only",
                        sg.c_str());
                    clear_lm_pf16_state(h);
                } else {
                    LmIoBindingTarget pf_target{};
                    pf_target.x_in_buf = &kv_ref.pf16_x_in_buf;
                    pf_target.x_out_buf = &kv_ref.pf16_x_out_buf;
                    pf_target.mask_buf = &kv_ref.pf16_mask_buf;
                    pf_target.cos_buf = &kv_ref.pf16_cos_buf;
                    pf_target.sin_buf = &kv_ref.pf16_sin_buf;
                    pf_target.k_in_bufs = &kv_ref.k_in_bufs;
                    pf_target.v_in_bufs = &kv_ref.v_in_bufs;
                    pf_target.k_out_bufs = &kv_ref.pf16_k_out_bufs;
                    pf_target.v_out_bufs = &kv_ref.pf16_v_out_bufs;
                    pf_target.in_name_strs = &kv_ref.pf16_in_name_strs;
                    pf_target.in_names = &kv_ref.pf16_in_names;
                    pf_target.in_tensors = &kv_ref.pf16_in_tensors;
                    pf_target.out_name_strs = &kv_ref.pf16_out_name_strs;
                    pf_target.out_names = &kv_ref.pf16_out_names;
                    pf_target.out_tensors = &kv_ref.pf16_out_tensors;

                    if (!bind_kv_session_io(
                            pf_in_descs, pf_out_descs, lm_mem_info, sg, "pf LM", pf_spec,
                            pf_target, &pf_err)) {
                        VOICE_QNN_LOGW(
                            "voice_accel_open_v3(%s): prefill I/O binding failed (%s); continuing with m=1-only",
                            sg.c_str(), pf_err.c_str());
                        clear_lm_pf16_state(h);
                    }
                }
            }
        } catch (const std::exception& e) {
            VOICE_QNN_LOGW(
                "voice_accel_open_v3(%s): prefill scratch/I/O setup threw (%s); continuing with m=1-only",
                sg.c_str(), e.what());
            clear_lm_pf16_state(h);
        } catch (...) {
            VOICE_QNN_LOGW(
                "voice_accel_open_v3(%s): prefill scratch/I/O setup threw unknown exception; continuing with m=1-only",
                sg.c_str());
            clear_lm_pf16_state(h);
        }
    }

    h->static_batch = kv_ref.b4 ? 4u : 1u;
    return VOICE_ACCEL_OK;
}

// Keep fixed physical lanes across decode steps, even when shorter sentences finish.
int32_t run_kv_batch(
    QnnPluginHandle*           h,
    const VoiceAccelRunParams* params,
    const VoiceTensorIn*       in,
    uint32_t                   ni,
    const VoiceTensorOut*      out,
    uint32_t                   no
) {
    std::lock_guard<std::mutex> lock(h->run_mu);
    auto* kv_ptr = std::get_if<std::unique_ptr<KvState>>(&h->state);
    if (!kv_ptr || !*kv_ptr) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "LM B4 state missing");
    }
    auto& kv = **kv_ptr;

    auto valid = [](const auto& t, const char* name, size_t n) {
        return t.name && t.data && std::strcmp(t.name, name) == 0 && t.rank == 1 && t.dims[0] == n;
    };
    // ABI v3 max_batch is library-wide. This read-only query reports the actual
    // per-shard capability after optional session creation and binding.
    if (ni == 1 && no == 1 && valid(in[0], "query_b4", 1) && valid(out[0], "b4_ready", 1)) {
        out[0].data[0] = kv.b4 ? 1.0f : 0.0f;
        clear_handle_error(h);
        return VOICE_ACCEL_OK;
    }
    if (!kv.b4 || no != 1 || !out->data || !out->name || ni == 0) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "LM B4 unavailable or invalid descriptors");
    }
    CallTimerGuard timer(h);
    auto& b = *kv.b4;
    const size_t S = kv.spec.max_seq;
    const size_t D = kv.spec.head_dim;
    const size_t H = kv.spec.hidden_dim;
    const size_t KV = kv.spec.kv_heads;
    const uint32_t L = kv.spec.layers;
    // Copy the verified B1 prefix once after each prefill. Decode never modifies B1 KV.
    if (ni == 1 && valid(in[0], "save_lane", 1) && valid(out[0], "saved", 1)) {
        const float lane = in[0].data[0];
        if (!(lane >= 0 && lane < 4) || lane != static_cast<int>(lane) ||
            kv.valid_len == 0 || kv.valid_len > S) {
            return set_handle_error_cstr(
                h, VOICE_ACCEL_ERR_INVALID, "LM B4 save_lane invalid lane or KV prefix length");
        }
        const size_t id = static_cast<size_t>(lane);
        b.positions[id] = kv.valid_len;
        const size_t count = KV * S * D;
        for (uint32_t l = 0; l < L; ++l) {
            std::copy_n(kv.k_in_bufs[l].data(), count, b.lm_k_in_bufs[l].data() + id * count);
            std::copy_n(kv.v_in_bufs[l].data(), count, b.lm_v_in_bufs[l].data() + id * count);
        }
        out[0].data[0] = static_cast<float>(b.positions[id]);
        clear_handle_error(h);
        return VOICE_ACCEL_OK;
    }
    if (ni != (kv.spec.has_rope ? 4u : 2u) || !valid(in[0], "x_in", 4 * H) ||
        !valid(in[1], "positions", 4) || !valid(out[0], "x_out", 4 * H) ||
        (kv.spec.has_rope && (!valid(in[2], "cos_t", 4 * D) || !valid(in[3], "sin_t", 4 * D)))) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "LM B4 invalid tensor descriptors");
    }
    if (!all_finite(in[0].data, 4 * H)) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "LM B4 non-finite x_in");
    }
    if (kv.spec.has_rope &&
        (!all_finite(in[2].data, 4 * D) || !all_finite(in[3].data, 4 * D))) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "LM B4 non-finite RoPE cos_t/sin_t");
    }
    for (size_t i = 0; i < 4; ++i) {
        const float pos = in[1].data[i];
        if (pos != -1 && (pos != b.positions[i] || b.positions[i] >= S || b.positions[i] == 0)) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "LM B4 position mismatch");
        }
        auto mask = b.lm_mask_buf.data() + i * (S + 1);
        const size_t n = pos == -1 ? 0 : b.positions[i];
        std::fill(mask, mask + n, 0.f);
        std::fill(mask + n, mask + S, kLmMaskNeg);
        mask[S] = 0;
    }
    std::copy_n(in[0].data, 4 * H, b.lm_x_in_buf.data());
    if (kv.spec.has_rope) {
        std::copy_n(in[2].data, 4 * D, b.lm_cos_buf.data());
        std::copy_n(in[3].data, 4 * D, b.lm_sin_buf.data());
    }
    try {
        bool used_ovr = false;
        const Ort::RunOptions& run_opts = select_run_opts(h, b.last_perf_hint, params->perf_hint, &used_ovr);
        ++h->aux_calls;
        const auto run_t0 = SteadyClock::now();
        b.session->Run(
            run_opts,
            b.lm_in_names.data(), b.lm_in_tensors.data(), b.lm_in_names.size(),
            b.lm_out_names.data(), b.lm_out_tensors.data(), b.lm_out_names.size());
        timer.record_run_role(2u, params->perf_hint, used_ovr, run_t0, SteadyClock::now());
        b.last_perf_hint = params->perf_hint;
    } catch (const std::exception& e) {
        b.positions.fill(0);
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, e.what());
    } catch (...) {
        b.positions.fill(0);
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, "voice_accel_run_v3: unknown LM B4 exception");
    }
    // Validate ALL output buffers (x_out, k_out, v_out) BEFORE committing any KV slice.
    const size_t b4_kv_out_elems = 4u * KV * D;
    if (!voice_qnn::validate_kv_outputs_finite(
            b.lm_x_out_buf.data(), 4u * H, b.lm_k_out_bufs, b.lm_v_out_bufs, b4_kv_out_elems)) {
        b.positions.fill(0);
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, "LM B4 non-finite output (x_out/k_out/v_out)");
    }
    for (size_t i = 0; i < 4; ++i) {
        if (in[1].data[i] == -1) continue;
        const size_t pos = b.positions[i]++;
        for (uint32_t l = 0; l < L; ++l) {
            for (size_t head = 0; head < KV; ++head) {
                const size_t row = i * KV + head;
                const size_t dst = (row * S + pos) * D;
                std::copy_n(b.lm_k_out_bufs[l].data() + row * D, D, b.lm_k_in_bufs[l].data() + dst);
                std::copy_n(b.lm_v_out_bufs[l].data() + row * D, D, b.lm_v_in_bufs[l].data() + dst);
            }
        }
    }
    std::copy_n(b.lm_x_out_buf.data(), 4 * H, out[0].data);
    clear_handle_error(h);
    return VOICE_ACCEL_OK;
}

int32_t run_kv_shard(
    QnnPluginHandle*           h,
    const VoiceAccelRunParams* params,
    const VoiceTensorIn*       inputs,
    uint32_t                   n_in,
    const VoiceTensorOut*      outputs,
    uint32_t                   n_out
) {
    auto* kv_ptr = std::get_if<std::unique_ptr<KvState>>(&h->state);
    if (!kv_ptr || !*kv_ptr) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "LM shard state missing");
    }
    auto& kv = **kv_ptr;

    if (params->batch_size != 1u) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_UNSUP,
            "voice_accel_run(" + h->subgraph_id + "): LM shard requires batch_size=1");
    }
    const uint32_t L = kv.spec.layers;
    const bool has_rope = kv.spec.has_rope;
    const size_t H = kv.spec.hidden_dim;
    const size_t KV = kv.spec.kv_heads;
    const size_t HD = kv.spec.head_dim;
    const size_t max_seq = kv.spec.max_seq;
    const uint32_t pos = params->seq_pos;
    if (pos >= max_seq) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run(" + h->subgraph_id + "): kv pos=" + std::to_string(pos) +
                " >= max_seq=" + std::to_string(max_seq));
    }

    const uint32_t expected_in = has_rope ? 3u : 1u;
    if (n_in != expected_in || n_out != 1u) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: LM shard tensor count mismatch");
    }
    const VoiceTensorIn* t_x = nullptr;
    const VoiceTensorIn* t_cos = nullptr;
    const VoiceTensorIn* t_sin = nullptr;
    for (uint32_t i = 0; i < n_in; ++i) {
        if (inputs[i].name == nullptr || inputs[i].data == nullptr) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: NULL LM input");
        }
        const VoiceTensorIn** slot = nullptr;
        if (std::strcmp(inputs[i].name, "x_in") == 0) slot = &t_x;
        else if (has_rope && std::strcmp(inputs[i].name, "cos_t") == 0) slot = &t_cos;
        else if (has_rope && std::strcmp(inputs[i].name, "sin_t") == 0) slot = &t_sin;
        else {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: unknown LM input");
        }
        if (*slot != nullptr) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: duplicate LM input");
        }
        *slot = &inputs[i];
    }

    if (outputs[0].name == nullptr || outputs[0].data == nullptr ||
        std::strcmp(outputs[0].name, "x_out") != 0) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: invalid LM output descriptor");
    }
    const VoiceTensorOut* t_out = &outputs[0];

    if (t_x == nullptr || (has_rope && (t_cos == nullptr || t_sin == nullptr))) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: missing required LM input");
    }

    if (t_x->rank != 3u || t_x->dims[0] != 1u || t_x->dims[2] != H ||
        t_out->rank != 3u || t_out->dims[0] != 1u || t_out->dims[2] != H ||
        t_x->dims[1] != t_out->dims[1]) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run(" + h->subgraph_id + "): x_in/x_out must be [1, seq_len, " +
                std::to_string(H) + "]");
    }
    const uint32_t seq_len = t_x->dims[1];
    if (seq_len == 0u || static_cast<size_t>(seq_len) > max_seq - static_cast<size_t>(pos)) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run(" + h->subgraph_id + "): pos+seq_len (" + std::to_string(pos) + "+" +
                std::to_string(seq_len) + ") exceeds max_seq=" + std::to_string(max_seq));
    }
    if (!all_finite(t_x->data, static_cast<size_t>(seq_len) * H)) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: non-finite LM x_in");
    }
    if (has_rope) {
        if (t_cos->rank != 4u || t_cos->dims[0] != 1u || t_cos->dims[1] != 1u ||
            t_cos->dims[2] != seq_len || t_cos->dims[3] != HD ||
            t_sin->rank != 4u || t_sin->dims[0] != 1u || t_sin->dims[1] != 1u ||
            t_sin->dims[2] != seq_len || t_sin->dims[3] != HD) {
            return set_handle_error(
                h, VOICE_ACCEL_ERR_INVALID,
                "voice_accel_run_v3: cos_t/sin_t must be rank-4 [1, 1, seq_len, " +
                    std::to_string(HD) + "]");
        }
        const size_t expected_rope = static_cast<size_t>(seq_len) * HD;
        if (!all_finite(t_cos->data, expected_rope) || !all_finite(t_sin->data, expected_rope)) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: non-finite RoPE cos_t/sin_t");
        }
    }

    if (params->perf_hint >= h->run_opts_by_perf.size()) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3: invalid perf_hint=" + std::to_string(params->perf_hint));
    }

    std::lock_guard<std::mutex> lock(h->run_mu);
    CallTimerGuard timer(h);

    uint32_t clear_start = 0u;
    uint32_t clear_count = 0u;
    uint32_t new_valid = 0u;
    uint32_t new_dirty = 0u;
    if (!voice_qnn::compute_lm_kv_clear_range(
            pos, kv.valid_len, kv.dirty_len, static_cast<uint32_t>(max_seq),
            &clear_start, &clear_count, &new_valid, &new_dirty)) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run(" + h->subgraph_id + "): pos=" + std::to_string(pos) +
                " exceeds valid KV prefix len=" + std::to_string(kv.valid_len));
    }
    if (clear_count > 0u) {
        const size_t clear_bytes = static_cast<size_t>(clear_count) * HD * sizeof(float);
        for (uint32_t li = 0; li < L; ++li) {
            for (size_t head = 0; head < KV; ++head) {
                const size_t off = (head * max_seq + static_cast<size_t>(clear_start)) * HD;
                std::memset(kv.k_in_bufs[li].data() + off, 0, clear_bytes);
                std::memset(kv.v_in_bufs[li].data() + off, 0, clear_bytes);
            }
        }
    }
    kv.valid_len = new_valid;
    kv.dirty_len = new_dirty;

    try {
        if (seq_len >= 2u && h->lm_pf16_session != nullptr &&
            static_cast<size_t>(seq_len) <= kv.prefill_chunk) {
            bool used_ovr = false;
            const Ort::RunOptions& run_opts =
                select_run_opts(h, h->pf16_last_perf_hint, params->perf_hint, &used_ovr);
            const size_t S = kv.prefill_chunk;
            const size_t total_kv = max_seq + S;
            for (size_t q = 0; q < S; ++q) {
                float* row = kv.pf16_mask_buf.data() + q * total_kv;
                for (size_t s = 0; s < pos; ++s) row[s] = 0.0f;
                for (size_t s = pos; s < max_seq; ++s) row[s] = kLmMaskNeg;
                for (size_t k = 0; k <= q; ++k) row[max_seq + k] = 0.0f;
                for (size_t k = q + 1; k < S; ++k) row[max_seq + k] = kLmMaskNeg;
            }

            const size_t valid_x = static_cast<size_t>(seq_len) * H;
            std::memcpy(kv.pf16_x_in_buf.data(), t_x->data, valid_x * sizeof(float));
            if (static_cast<size_t>(seq_len) < S) {
                std::memset(
                    kv.pf16_x_in_buf.data() + valid_x,
                    0,
                    (S - static_cast<size_t>(seq_len)) * H * sizeof(float));
            }
            if (has_rope) {
                const size_t valid_rope = static_cast<size_t>(seq_len) * HD;
                std::memcpy(kv.pf16_cos_buf.data(), t_cos->data, valid_rope * sizeof(float));
                std::memcpy(kv.pf16_sin_buf.data(), t_sin->data, valid_rope * sizeof(float));
                for (size_t q = seq_len; q < S; ++q) {
                    float* c_dst = kv.pf16_cos_buf.data() + q * HD;
                    float* s_dst = kv.pf16_sin_buf.data() + q * HD;
                    std::fill(c_dst, c_dst + HD, 1.0f);
                    std::fill(s_dst, s_dst + HD, 0.0f);
                }
            }

            ++h->pf_calls;
            const auto run_t0 = SteadyClock::now();
            h->lm_pf16_session->Run(
                run_opts,
                kv.pf16_in_names.data(), kv.pf16_in_tensors.data(), kv.pf16_in_names.size(),
                kv.pf16_out_names.data(), kv.pf16_out_tensors.data(), kv.pf16_out_names.size());
            timer.record_run_role(1u, params->perf_hint, used_ovr, run_t0, SteadyClock::now());
            h->pf16_last_perf_hint = params->perf_hint;

            // Validate ALL active output slices (x_out, k_out, v_out) BEFORE scattering into KV.
            if (!voice_qnn::validate_kv_chunk_outputs_finite(
                    kv.pf16_x_out_buf.data(), valid_x,
                    kv.pf16_k_out_bufs, kv.pf16_v_out_bufs,
                    KV, S, static_cast<size_t>(seq_len), HD)) {
                kv.valid_len = 0u;
                kv.dirty_len = static_cast<uint32_t>(max_seq);
                return set_handle_error_cstr(
                    h, VOICE_ACCEL_ERR_RUNTIME,
                    "voice_accel_run_v3: LM prefill non-finite output (x_out/k_out/v_out)");
            }

            // Scatter ONLY valid [0..seq_len) tokens per head from [1, KV, S, HD] into [1, KV, max_seq, HD].
            const size_t copy_bytes = static_cast<size_t>(seq_len) * HD * sizeof(float);
            for (uint32_t li = 0; li < L; ++li) {
                for (size_t head = 0; head < KV; ++head) {
                    const size_t dst_off = (head * max_seq + static_cast<size_t>(pos)) * HD;
                    const size_t src_off = (head * S) * HD;
                    std::memcpy(
                        kv.k_in_bufs[li].data() + dst_off,
                        kv.pf16_k_out_bufs[li].data() + src_off,
                        copy_bytes);
                    std::memcpy(
                        kv.v_in_bufs[li].data() + dst_off,
                        kv.pf16_v_out_bufs[li].data() + src_off,
                        copy_bytes);
                }
            }
            std::memcpy(t_out->data, kv.pf16_x_out_buf.data(), valid_x * sizeof(float));
        } else {
            // Single-token decode (seq_len == 1) or fallback when chunked prefill context is absent/smaller.
            const size_t kv_out_elems = KV * HD;
            for (uint32_t q = 0; q < seq_len; ++q) {
                const uint32_t cur_pos = pos + q;
                for (size_t s = 0; s < cur_pos; ++s) {
                    kv.mask_buf[s] = 0.0f;
                }
                for (size_t s = cur_pos; s < max_seq; ++s) {
                    kv.mask_buf[s] = kLmMaskNeg;
                }
                kv.mask_buf[max_seq] = 0.0f;

                std::memcpy(
                    kv.x_in_buf.data(),
                    t_x->data + static_cast<size_t>(q) * H,
                    H * sizeof(float));
                if (has_rope) {
                    std::memcpy(
                        kv.cos_buf.data(),
                        t_cos->data + static_cast<size_t>(q) * HD,
                        HD * sizeof(float));
                    std::memcpy(
                        kv.sin_buf.data(),
                        t_sin->data + static_cast<size_t>(q) * HD,
                        HD * sizeof(float));
                }

                bool used_ovr = false;
                const Ort::RunOptions& run_opts =
                    select_run_opts(h, h->session_last_perf_hint, params->perf_hint, &used_ovr);
                ++h->primary_calls;
                const auto run_t0 = SteadyClock::now();
                h->session->Run(
                    run_opts,
                    kv.in_names.data(), kv.in_tensors.data(), kv.in_names.size(),
                    kv.out_names.data(), kv.out_tensors.data(), kv.out_names.size());
                timer.record_run_role(0u, params->perf_hint, used_ovr, run_t0, SteadyClock::now());
                h->session_last_perf_hint = params->perf_hint;

                // Validate ALL outputs (x_out, k_out, v_out) BEFORE scattering into persistent KV.
                if (!voice_qnn::validate_kv_outputs_finite(
                        kv.x_out_buf.data(), H, kv.k_out_bufs, kv.v_out_bufs, kv_out_elems)) {
                    kv.valid_len = 0u;
                    kv.dirty_len = static_cast<uint32_t>(max_seq);
                    return set_handle_error_cstr(
                        h, VOICE_ACCEL_ERR_RUNTIME,
                        "voice_accel_run_v3: LM decode non-finite output (x_out/k_out/v_out)");
                }

                for (uint32_t li = 0; li < L; ++li) {
                    for (size_t head = 0; head < KV; ++head) {
                        const size_t dst_off = (head * max_seq + static_cast<size_t>(cur_pos)) * HD;
                        const size_t src_off = head * HD;
                        std::memcpy(
                            kv.k_in_bufs[li].data() + dst_off,
                            kv.k_out_bufs[li].data() + src_off,
                            HD * sizeof(float));
                        std::memcpy(
                            kv.v_in_bufs[li].data() + dst_off,
                            kv.v_out_bufs[li].data() + src_off,
                            HD * sizeof(float));
                    }
                }

                std::memcpy(
                    t_out->data + static_cast<size_t>(q) * H,
                    kv.x_out_buf.data(),
                    H * sizeof(float));
            }
        }

        kv.valid_len = pos + seq_len;
        kv.dirty_len = std::max(kv.dirty_len, kv.valid_len);
        clear_handle_error(h);
        return VOICE_ACCEL_OK;
    } catch (const std::exception& e) {
        kv.valid_len = 0u;
        kv.dirty_len = static_cast<uint32_t>(max_seq);
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, e.what());
    } catch (...) {
        kv.valid_len = 0u;
        kv.dirty_len = static_cast<uint32_t>(max_seq);
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, "voice_accel_run_v3: unknown LM exception");
    }
}

}  // namespace voice_qnn_plugin
