// ExecMode::RecurrentStateful executor (multi-slot FP16 recurrent+KV with verify/override/rollback).

#include "plugin_internal.h"

namespace voice_qnn_plugin {

int32_t init_recurrent_executor(
    QnnPluginHandle*                          h,
    const std::vector<voice_qnn::TensorDesc>& in_descs,
    const std::vector<voice_qnn::TensorDesc>& out_descs,
    bool                                      aux_is_v8,
    bool                                      htp_shared_enabled,
    std::string*                              err_out
) {
    const std::string& sg = h->subgraph_id;
    auto bank = std::make_unique<RecurrentState>();
    std::string rec_err;
    if (!voice_qnn::infer_recurrent_spec(in_descs, out_descs, &bank->spec, &rec_err)) {
        if (err_out) *err_out = "voice_accel_open_v3(" + sg + "): " + rec_err;
        return VOICE_ACCEL_ERR_INVALID;
    }

    size_t max_n = bank->spec.seq_len;
    size_t max_tap = 0u;
    size_t max_trace = 0u;
    auto note_spec_caps = [&](const voice_qnn::RecurrentSpec& s) -> bool {
        max_n = std::max(max_n, s.seq_len);
        if (s.has_tap_out) {
            size_t elems = 0u;
            if (!checked_mul_size(s.seq_len, s.tap_cols, &elems)) return false;
            max_tap = std::max(max_tap, elems);
        }
        if (s.has_gdn_trace) {
            size_t elems = 0u;
            if (!checked_mul_size(s.trace_rows, s.trace_cols, &elems)) return false;
            max_trace = std::max(max_trace, elems);
        }
        return true;
    };
    if (!note_spec_caps(bank->spec)) {
        if (err_out) *err_out = "voice_accel_open_v3(" + sg + "): recurrent output size overflow";
        return VOICE_ACCEL_ERR_INVALID;
    }

    if (h->lm_pf16_session != nullptr) {
        try {
            std::vector<voice_qnn::TensorDesc> pf_in_descs;
            std::vector<voice_qnn::TensorDesc> pf_out_descs;
            reflect_session_io(*h->lm_pf16_session, &pf_in_descs, &pf_out_descs);
            voice_qnn::RecurrentSpec pf_spec;
            std::string pf_err;
            if (voice_qnn::infer_recurrent_spec(pf_in_descs, pf_out_descs, &pf_spec, &pf_err) &&
                voice_qnn::recurrent_sibling_compatible(bank->spec, pf_spec) &&
                note_spec_caps(pf_spec)) {
                bank->pf_spec = pf_spec;
                bank->pf_seq_len = pf_spec.seq_len;
            } else {
                VOICE_QNN_LOGW("%s: ignoring incompatible recurrent pf sibling (%s)", sg.c_str(), pf_err.c_str());
                clear_lm_pf16_state(h);
            }
        } catch (...) {
            clear_lm_pf16_state(h);
        }
    }

    if (h->aux_session != nullptr) {
        if (!aux_is_v8) {
            h->aux_session.reset();
        } else {
            try {
                std::vector<voice_qnn::TensorDesc> v_in_descs;
                std::vector<voice_qnn::TensorDesc> v_out_descs;
                reflect_session_io(*h->aux_session, &v_in_descs, &v_out_descs);
                voice_qnn::RecurrentSpec v_spec;
                std::string v_err;
                if (voice_qnn::infer_recurrent_spec(v_in_descs, v_out_descs, &v_spec, &v_err) &&
                    voice_qnn::recurrent_sibling_compatible(bank->spec, v_spec) &&
                    v_spec.seq_len != bank->pf_seq_len &&
                    note_spec_caps(v_spec)) {
                    bank->verify_spec = v_spec;
                    bank->verify_seq_len = v_spec.seq_len;
                } else {
                    VOICE_QNN_LOGW("%s: ignoring incompatible recurrent verify sibling (%s)",
                                   sg.c_str(), v_err.c_str());
                    h->aux_session.reset();
                }
            } catch (...) {
                h->aux_session.reset();
            }
        }
    }

    try_init_htp_shared(*h->session, htp_shared_enabled, sg.c_str(), "primary",
                        &bank->shared_mem_info, &bank->shared_alloc);

    size_t kv_new_tmp = 0u, kv_new_cap = 0u, gdn_cap = 0u;
    if (!checked_mul_size(bank->spec.kv_heads, max_n, &kv_new_tmp) ||
        !checked_mul_size(kv_new_tmp, bank->spec.head_dim, &kv_new_cap) ||
        !checked_mul_size(bank->spec.gdn_rows, bank->spec.gdn_cols, &gdn_cap)) {
        if (err_out) *err_out = "voice_accel_open_v3(" + sg + "): recurrent buffer size overflow";
        return VOICE_ACCEL_ERR_INVALID;
    }
    bank->k_new_buf.assign_zero(bank->shared_alloc, kv_new_cap);
    bank->v_new_buf.assign_zero(bank->shared_alloc, kv_new_cap);
    bank->gdn_stage_buf.assign_zero(bank->shared_alloc, gdn_cap);
    if (max_tap > 0u) {
        bank->tap_out_buf.assign_zero(bank->shared_alloc, max_tap);
    }
    if (max_trace > 0u) {
        bank->trace_out_buf.assign_zero(bank->shared_alloc, max_trace);
    }

    h->state = std::move(bank);
    h->static_batch = 1u;
    return VOICE_ACCEL_OK;
}

int32_t run_recurrent_stateful(
    QnnPluginHandle*           h,
    const VoiceAccelRunParams* params,
    const VoiceTensorIn*       inputs,
    uint32_t                   n_in,
    const VoiceTensorOut*      outputs,
    uint32_t                   n_out
) {
    auto* bank_ptr = std::get_if<std::unique_ptr<RecurrentState>>(&h->state);
    if (!bank_ptr || !*bank_ptr || params->batch_size != 1u ||
        (n_in != 2u && n_in != 3u) || n_out < 1u || n_out > 4u || outputs == nullptr) {
        return set_handle_error_cstr(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3: recurrent stateful requires batch=1, 2..3 inputs, 1..4 outputs");
    }
    // See `graph_plan.h` for the ABI v3 `seq_pos` slot-packing contract.
    const uint32_t slot_id = voice_qnn::recurrent_slot_id(params->seq_pos);
    const uint32_t pos = voice_qnn::recurrent_seq_pos(params->seq_pos);
    auto& bank = **bank_ptr;
    if (slot_id >= voice_qnn::kRecurrentMaxSlots) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3(" + h->subgraph_id + "): invalid recurrent slot_id=" + std::to_string(slot_id));
    }

    const VoiceTensorIn* h_in = nullptr;
    const VoiceTensorIn* c_in = nullptr;
    const VoiceTensorIn* g_in = nullptr;
    for (uint32_t i = 0; i < n_in; ++i) {
        if (!inputs[i].name || !inputs[i].data) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: NULL recurrent input");
        }
        const VoiceTensorIn** dst = nullptr;
        if (std::strcmp(inputs[i].name, "hidden_in") == 0) dst = &h_in;
        else if (std::strcmp(inputs[i].name, "ctrl_in") == 0) dst = &c_in;
        else if (std::strcmp(inputs[i].name, "gdn_in") == 0) dst = &g_in;
        else return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: unknown recurrent input");
        if (*dst != nullptr) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: duplicate recurrent input");
        }
        *dst = &inputs[i];
    }

    const VoiceTensorOut* h_out = nullptr;
    const VoiceTensorOut* tap_out_req = nullptr;
    const VoiceTensorOut* trace_out_req = nullptr;
    const VoiceTensorOut* gdn_out_req = nullptr;
    for (uint32_t i = 0; i < n_out; ++i) {
        if (!outputs[i].name || !outputs[i].data) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: NULL recurrent output");
        }
        const VoiceTensorOut** dst = nullptr;
        if (std::strcmp(outputs[i].name, "hidden_out") == 0) dst = &h_out;
        else if (std::strcmp(outputs[i].name, "tap_out") == 0) dst = &tap_out_req;
        else if (std::strcmp(outputs[i].name, "gdn_trace") == 0) dst = &trace_out_req;
        else if (std::strcmp(outputs[i].name, "gdn_out") == 0) dst = &gdn_out_req;
        else return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: unknown recurrent output");
        if (*dst != nullptr) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: duplicate recurrent output");
        }
        *dst = &outputs[i];
    }

    if (!h_in || !c_in || !h_out || h_in->rank != 2u || c_in->rank != 2u || h_out->rank != 2u) {
        return set_handle_error_cstr(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3: recurrent stateful tensor name/rank mismatch");
    }

    const size_t n = h_in->dims[0];
    Ort::Session* active_session = nullptr;
    const voice_qnn::RecurrentSpec* active_spec = nullptr;
    uint32_t* active_last_perf = nullptr;
    if (n == bank.spec.seq_len) {
        active_session = h->session.get();
        active_spec = &bank.spec;
        active_last_perf = &h->session_last_perf_hint;
    } else if (bank.pf_seq_len > 1u && n == bank.pf_seq_len && h->lm_pf16_session != nullptr) {
        active_session = h->lm_pf16_session.get();
        active_spec = &bank.pf_spec;
        active_last_perf = &h->pf16_last_perf_hint;
    } else if (bank.verify_seq_len > 1u && n == bank.verify_seq_len && h->aux_session != nullptr) {
        active_session = h->aux_session.get();
        active_spec = &bank.verify_spec;
        active_last_perf = &h->aux_last_perf_hint;
    } else {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3(" + h->subgraph_id + "): unsupported recurrent seq_len=" + std::to_string(n));
    }
    const auto& spec = *active_spec;
    if (h_in->dims[1] != spec.hidden_dim || c_in->dims[0] != n || c_in->dims[1] != spec.ctrl_dim ||
        h_out->dims[0] != n || h_out->dims[1] != spec.hidden_dim) {
        return set_handle_error_cstr(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3: recurrent stateful tensor shape mismatch");
    }
    if (g_in != nullptr &&
        (g_in->rank != 2u || g_in->dims[0] != spec.gdn_rows || g_in->dims[1] != spec.gdn_cols)) {
        return set_handle_error_cstr(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3: recurrent gdn_in override shape mismatch");
    }
    if (tap_out_req != nullptr &&
        (!spec.has_tap_out || tap_out_req->rank != 2u ||
         tap_out_req->dims[0] != n || tap_out_req->dims[1] != spec.tap_cols)) {
        return set_handle_error_cstr(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3: recurrent tap_out unavailable or shape mismatch");
    }
    if (trace_out_req != nullptr &&
        (!spec.has_gdn_trace || trace_out_req->rank != 2u ||
         trace_out_req->dims[0] != spec.trace_rows || trace_out_req->dims[1] != spec.trace_cols)) {
        return set_handle_error_cstr(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3: recurrent gdn_trace unavailable or shape mismatch");
    }
    if (gdn_out_req != nullptr &&
        (gdn_out_req->rank != 2u || gdn_out_req->dims[0] != spec.gdn_rows || gdn_out_req->dims[1] != spec.gdn_cols)) {
        return set_handle_error_cstr(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3: recurrent gdn_out shape mismatch");
    }
    if (n == 0u || n > spec.max_seq || static_cast<size_t>(pos) > spec.max_seq - n) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3(" + h->subgraph_id + "): pos+n exceeds max_seq");
    }

    const size_t h_elems = n * spec.hidden_dim;
    const size_t c_elems = n * spec.ctrl_dim;
    const size_t gdn_elems = spec.gdn_rows * spec.gdn_cols;
    if (!all_finite(h_in->data, h_elems) || !all_finite(c_in->data, c_elems) ||
        (g_in != nullptr && !all_finite(g_in->data, gdn_elems))) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3(" + h->subgraph_id + "): non-finite input element");
    }

    std::lock_guard<std::mutex> lock(h->run_mu);
    CallTimerGuard timer(h);
    auto& slot = bank.slots[slot_id];
    if (!voice_qnn::recurrent_pos_valid_with_override(pos, slot.valid_len, g_in != nullptr)) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3(" + h->subgraph_id + "): non-contiguous recurrent pos=" +
                std::to_string(pos) + " expected=" + std::to_string(slot.valid_len));
    }
    const size_t kv_elems = spec.kv_heads * spec.max_seq * spec.head_dim;
    if (!slot.ready) {
        try {
            voice_qnn::init_recurrent_slot_strong(
                &slot.ready,
                [&]() {
                    slot.gdn_buf[0].assign_zero(bank.shared_alloc, gdn_elems);
                    slot.gdn_buf[1].assign_zero(bank.shared_alloc, gdn_elems);
                    slot.k_buf.assign_zero(bank.shared_alloc, kv_elems);
                    slot.v_buf.assign_zero(bank.shared_alloc, kv_elems);
                    slot.gdn_parity = 0;
                    slot.valid_len = 0u;
                },
                [&]() { slot.release(); });
        } catch (const std::exception& e) {
            return set_handle_error(
                h, VOICE_ACCEL_ERR_RUNTIME,
                "voice_accel_run_v3(" + h->subgraph_id + "): recurrent slot alloc failed: " + e.what());
        } catch (...) {
            return set_handle_error_cstr(
                h, VOICE_ACCEL_ERR_RUNTIME,
                "voice_accel_run_v3: recurrent slot alloc failed");
        }
    } else if (pos == 0u && g_in == nullptr) {
        slot.gdn_buf[0].zero();
        slot.k_buf.zero();
        slot.v_buf.zero();
        slot.gdn_parity = 0;
        slot.valid_len = 0u;
    }

    try {
        const bool is_reset = (pos == 0u);
        const int cur = slot.gdn_parity;
        const int nxt = cur ^ 1;
        if (g_in != nullptr) {
            if (!voice_qnn::convert_f32_to_f16_checked(g_in->data, bank.gdn_stage_buf.data(), gdn_elems)) {
                return set_handle_error(
                    h, VOICE_ACCEL_ERR_INVALID,
                    "voice_accel_run_v3(" + h->subgraph_id + "): gdn_in overflows FP16");
            }
        }
        auto* gdn_in_buf = (g_in != nullptr) ? &bank.gdn_stage_buf : &slot.gdn_buf[cur];
        auto* k_in_buf = &slot.k_buf;
        auto* v_in_buf = &slot.v_buf;
        const uint32_t prev_valid_len = slot.valid_len;
        if (is_reset && g_in != nullptr && prev_valid_len > 0u) {
            if (bank.zero_kv_buf.empty()) {
                bank.zero_kv_buf.assign_zero(bank.shared_alloc, kv_elems);
            }
            k_in_buf = &bank.zero_kv_buf;
            v_in_buf = &bank.zero_kv_buf;
        }
        struct RecurrentKvTailGuard {
            uint16_t* k_buf = nullptr;
            uint16_t* v_buf = nullptr;
            const uint16_t* k_backup = nullptr;
            const uint16_t* v_backup = nullptr;
            size_t kv_heads = 0u;
            size_t max_seq = 0u;
            size_t head_dim = 0u;
            uint32_t pos = 0u;
            uint32_t valid_len = 0u;
            bool active = false;
            RecurrentKvTailGuard() = default;
            RecurrentKvTailGuard(const RecurrentKvTailGuard&) = delete;
            RecurrentKvTailGuard& operator=(const RecurrentKvTailGuard&) = delete;
            void activate(
                uint16_t* kb, uint16_t* vb,
                const uint16_t* kbk, const uint16_t* vbk,
                size_t heads, size_t cap, size_t hd, uint32_t p, uint32_t vlen
            ) noexcept {
                k_buf = kb; v_buf = vb; k_backup = kbk; v_backup = vbk;
                kv_heads = heads; max_seq = cap; head_dim = hd; pos = p; valid_len = vlen;
                active = true;
            }
            void commit() noexcept { active = false; }
            ~RecurrentKvTailGuard() noexcept {
                if (active) {
                    voice_qnn::restore_recurrent_kv_tail_u16(
                        k_buf, v_buf, k_backup, v_backup,
                        kv_heads, max_seq, head_dim, pos, valid_len);
                }
            }
        } kv_tail_guard;
        if (!is_reset && g_in != nullptr && pos < prev_valid_len) {
            if (!voice_qnn::save_and_zero_recurrent_kv_tail_u16(
                    slot.k_buf.data(), slot.v_buf.data(),
                    &bank.k_tail_backup, &bank.v_tail_backup,
                    spec.kv_heads, spec.max_seq, spec.head_dim, pos, prev_valid_len)) {
                return set_handle_error(
                    h, VOICE_ACCEL_ERR_INVALID,
                    "voice_accel_run_v3(" + h->subgraph_id + "): invalid recurrent KV rewind range");
            }
            kv_tail_guard.activate(
                slot.k_buf.data(), slot.v_buf.data(),
                bank.k_tail_backup.data(), bank.v_tail_backup.data(),
                spec.kv_heads, spec.max_seq, spec.head_dim, pos, prev_valid_len);
        }

        const std::array<int64_t, 2> sh_h{static_cast<int64_t>(n), static_cast<int64_t>(spec.hidden_dim)};
        const std::array<int64_t, 2> sh_c{static_cast<int64_t>(n), static_cast<int64_t>(spec.ctrl_dim)};
        const std::array<int64_t, 2> sh_g{static_cast<int64_t>(spec.gdn_rows), static_cast<int64_t>(spec.gdn_cols)};
        const std::array<int64_t, 3> sh_kv{
            static_cast<int64_t>(spec.kv_heads),
            static_cast<int64_t>(spec.max_seq),
            static_cast<int64_t>(spec.head_dim)};
        const std::array<int64_t, 3> sh_kv_new{
            static_cast<int64_t>(spec.kv_heads),
            static_cast<int64_t>(n),
            static_cast<int64_t>(spec.head_dim)};
        const size_t kv_new_elems = spec.kv_heads * n * spec.head_dim;

        static constexpr const char* kInNames[5] = {"hidden_in", "ctrl_in", "gdn_in", "k_in", "v_in"};
        const OrtMemoryInfo* cpu_mi = static_cast<const OrtMemoryInfo*>(h->mem_info);

        std::array<Ort::Value, 5> in_vals{
            Ort::Value::CreateTensor<float>(h->mem_info, const_cast<float*>(h_in->data), h_elems, sh_h.data(), sh_h.size()),
            Ort::Value::CreateTensor<float>(h->mem_info, const_cast<float*>(c_in->data), c_elems, sh_c.data(), sh_c.size()),
            Ort::Value::CreateTensor(gdn_in_buf->mem_info(bank.shared_mem_info, cpu_mi), gdn_in_buf->data(), gdn_elems * sizeof(uint16_t), sh_g.data(), sh_g.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16),
            Ort::Value::CreateTensor(k_in_buf->mem_info(bank.shared_mem_info, cpu_mi), k_in_buf->data(), kv_elems * sizeof(uint16_t), sh_kv.data(), sh_kv.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16),
            Ort::Value::CreateTensor(v_in_buf->mem_info(bank.shared_mem_info, cpu_mi), v_in_buf->data(), kv_elems * sizeof(uint16_t), sh_kv.data(), sh_kv.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16),
        };

        std::array<const char*, 6> out_names{};
        std::vector<Ort::Value> out_vals;
        out_vals.reserve(6u);
        size_t no_graph = 0u;
        out_names[no_graph++] = "hidden_out";
        out_vals.push_back(Ort::Value::CreateTensor<float>(h->mem_info, h_out->data, h_elems, sh_h.data(), sh_h.size()));
        out_names[no_graph++] = "gdn_out";
        out_vals.push_back(Ort::Value::CreateTensor(slot.gdn_buf[nxt].mem_info(bank.shared_mem_info, cpu_mi), slot.gdn_buf[nxt].data(), gdn_elems * sizeof(uint16_t), sh_g.data(), sh_g.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16));
        out_names[no_graph++] = "k_new";
        out_vals.push_back(Ort::Value::CreateTensor(bank.k_new_buf.mem_info(bank.shared_mem_info, cpu_mi), bank.k_new_buf.data(), kv_new_elems * sizeof(uint16_t), sh_kv_new.data(), sh_kv_new.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16));
        out_names[no_graph++] = "v_new";
        out_vals.push_back(Ort::Value::CreateTensor(bank.v_new_buf.mem_info(bank.shared_mem_info, cpu_mi), bank.v_new_buf.data(), kv_new_elems * sizeof(uint16_t), sh_kv_new.data(), sh_kv_new.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16));
        const std::array<int64_t, 2> sh_tap{static_cast<int64_t>(n), static_cast<int64_t>(spec.tap_cols)};
        const size_t tap_elems = spec.has_tap_out ? (n * spec.tap_cols) : 0u;
        if (spec.has_tap_out) {
            out_names[no_graph++] = "tap_out";
            out_vals.push_back(Ort::Value::CreateTensor(bank.tap_out_buf.mem_info(bank.shared_mem_info, cpu_mi), bank.tap_out_buf.data(), tap_elems * sizeof(uint16_t), sh_tap.data(), sh_tap.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16));
        }
        const std::array<int64_t, 2> sh_tr{static_cast<int64_t>(spec.trace_rows), static_cast<int64_t>(spec.trace_cols)};
        const size_t tr_elems = spec.has_gdn_trace ? (spec.trace_rows * spec.trace_cols) : 0u;
        if (spec.has_gdn_trace) {
            out_names[no_graph++] = "gdn_trace";
            out_vals.push_back(Ort::Value::CreateTensor(bank.trace_out_buf.mem_info(bank.shared_mem_info, cpu_mi), bank.trace_out_buf.data(), tr_elems * sizeof(uint16_t), sh_tr.data(), sh_tr.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16));
        }

        bool used_ovr = false;
        const Ort::RunOptions& run_opts = select_run_opts(h, *active_last_perf, params->perf_hint, &used_ovr);
        const size_t role_idx = (active_session == h->session.get()) ? 0u
                              : (active_session == h->lm_pf16_session.get()) ? 1u
                              : 2u;
        if (role_idx == 0u) ++h->primary_calls;
        else if (role_idx == 1u) ++h->pf_calls;
        else ++h->aux_calls;
        const auto run_t0 = SteadyClock::now();
        active_session->Run(
            run_opts,
            kInNames, in_vals.data(), in_vals.size(),
            out_names.data(), out_vals.data(), no_graph);
        timer.record_run_role(role_idx, params->perf_hint, used_ovr, run_t0, SteadyClock::now());
        *active_last_perf = params->perf_hint;

        if (!all_finite(h_out->data, h_elems)) {
            return set_handle_error(
                h, VOICE_ACCEL_ERR_RUNTIME,
                "voice_accel_run_v3(" + h->subgraph_id + "): non-finite hidden_out");
        }
        if (!voice_qnn::try_commit_recurrent_step(
                &slot.gdn_parity, &slot.valid_len, pos, static_cast<uint32_t>(n), nxt,
                slot.gdn_buf[nxt].data(), gdn_elems,
                bank.k_new_buf.data(), bank.v_new_buf.data(), kv_new_elems,
                bank.tap_out_buf.data(), tap_elems,
                bank.trace_out_buf.data(), tr_elems)) {
            return set_handle_error(
                h, VOICE_ACCEL_ERR_RUNTIME,
                "voice_accel_run_v3(" + h->subgraph_id + "): non-finite FP16 recurrent output");
        }
        if (tap_out_req) convert_f16_to_f32(bank.tap_out_buf.data(), tap_out_req->data, tap_elems);
        if (trace_out_req) convert_f16_to_f32(bank.trace_out_buf.data(), trace_out_req->data, tr_elems);
        if (gdn_out_req) convert_f16_to_f32(slot.gdn_buf[nxt].data(), gdn_out_req->data, gdn_elems);

        kv_tail_guard.commit();
        if (is_reset && g_in != nullptr) {
            slot.k_buf.zero();
            slot.v_buf.zero();
        }
        const size_t row_u16 = n * spec.head_dim;
        for (size_t head = 0; head < spec.kv_heads; ++head) {
            const size_t src_off = head * row_u16;
            const size_t dst_off = (head * spec.max_seq + pos) * spec.head_dim;
            std::memcpy(slot.k_buf.data() + dst_off, bank.k_new_buf.data() + src_off, row_u16 * sizeof(uint16_t));
            std::memcpy(slot.v_buf.data() + dst_off, bank.v_new_buf.data() + src_off, row_u16 * sizeof(uint16_t));
        }
        clear_handle_error(h);
        return VOICE_ACCEL_OK;
    } catch (const std::exception& e) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, e.what());
    } catch (...) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, "voice_accel_run_v3: unknown recurrent exception");
    }
}

}  // namespace voice_qnn_plugin
