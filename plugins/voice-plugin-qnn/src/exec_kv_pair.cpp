// ExecMode::KvPairStateful executor (paired FP16 draft + append KV state bank).

#include "plugin_internal.h"

namespace voice_qnn_plugin {

int32_t init_kv_pair_executor(
    QnnPluginHandle*                          h,
    const std::vector<voice_qnn::TensorDesc>& in_descs,
    const std::vector<voice_qnn::TensorDesc>& out_descs,
    bool                                      aux_is_append,
    bool                                      htp_shared_enabled,
    bool                                      append_htp_shared_enabled,
    std::string*                              err_out
) {
    const std::string& sg = h->subgraph_id;
    clear_lm_pf16_state(h);

    auto bank = std::make_unique<KvPairState>();
    std::string kp_err;
    if (!voice_qnn::infer_kv_pair_spec(in_descs, out_descs, &bank->spec, &kp_err)) {
        if (err_out) *err_out = "voice_accel_open_v3(" + sg + "): " + kp_err;
        return VOICE_ACCEL_ERR_INVALID;
    }

    if (aux_is_append) {
        if (h->aux_session == nullptr) {
            if (err_out) *err_out = "voice_accel_open_v3(" + sg + "): mandatory append session missing";
            return VOICE_ACCEL_ERR_RUNTIME;
        }
        std::string a_err;
        try {
            std::vector<voice_qnn::TensorDesc> a_in_descs;
            std::vector<voice_qnn::TensorDesc> a_out_descs;
            reflect_session_io(*h->aux_session, &a_in_descs, &a_out_descs);
            voice_qnn::KvPairAppendSpec a_spec;
            if (!voice_qnn::infer_kv_pair_append_spec(bank->spec, a_in_descs, a_out_descs, &a_spec, &a_err)) {
                VOICE_QNN_LOGW("%s: invalid kv_pair append session (%s)", sg.c_str(), a_err.c_str());
                if (err_out) *err_out = "voice_accel_open_v3(" + sg + "): " + a_err;
                return VOICE_ACCEL_ERR_INVALID;
            }
            bank->append_spec = a_spec;
            bank->has_append = true;
        } catch (...) {
            VOICE_QNN_LOGW("%s: failed reflecting kv_pair append session", sg.c_str());
            if (err_out) *err_out = "voice_accel_open_v3(" + sg + "): failed reflecting kv_pair append session";
            return VOICE_ACCEL_ERR_RUNTIME;
        }
    } else {
        h->aux_session.reset();
    }

    try_init_htp_shared(*h->session, htp_shared_enabled, sg.c_str(), "primary",
                        &bank->shared_mem_info, &bank->shared_alloc);
    if (bank->shared_alloc != nullptr) {
        // Eagerly claim slot 0's QnnHtpShared KV buffers while the draft domain is active
        // (before later subgraphs open separate CDSP domains that can exhaust mappings).
        const auto& spec = bank->spec;
        size_t kv_t1 = 0u, kv_t2 = 0u, kv_elems = 0u;
        if (!checked_mul_size(spec.layers, spec.kv_heads, &kv_t1) ||
            !checked_mul_size(kv_t1, spec.max_seq, &kv_t2) ||
            !checked_mul_size(kv_t2, spec.head_dim, &kv_elems)) {
            if (err_out) *err_out = "voice_accel_open_v3(" + sg + "): kv_pair slot buffer overflow";
            return VOICE_ACCEL_ERR_INVALID;
        }
        if (kv_elems > 0u) {
            auto& slot0 = bank->slots[0];
            bool shared_slot_ok = false;
            try {
                voice_qnn::init_recurrent_slot_strong(&slot0.ready, [&]() {
                    slot0.k_buf.assign_zero(bank->shared_alloc, kv_elems);
                    slot0.v_buf.assign_zero(bank->shared_alloc, kv_elems);
                    slot0.valid_len = 0u;
                }, [&]() { slot0.release(); });
                shared_slot_ok = (slot0.k_buf.alloc != nullptr) && (slot0.v_buf.alloc != nullptr);
            } catch (const std::exception& e) {
                VOICE_QNN_LOGW("%s: QnnHtpShared slot0 prealloc failed (%s); falling back to CPU buffers",
                               sg.c_str(), e.what());
            } catch (...) {
                VOICE_QNN_LOGW("%s: QnnHtpShared slot0 prealloc failed; falling back to CPU buffers",
                               sg.c_str());
            }
            if (!shared_slot_ok) {
                VOICE_QNN_LOGW("%s: QnnHtpShared slot0 prealloc incomplete; falling back to CPU buffers",
                               sg.c_str());
                slot0.release();
                release_htp_shared(bank->shared_mem_info, bank->shared_alloc);
                voice_qnn::init_recurrent_slot_strong(&slot0.ready, [&]() {
                    slot0.k_buf.assign_zero(nullptr, kv_elems);
                    slot0.v_buf.assign_zero(nullptr, kv_elems);
                    slot0.valid_len = 0u;
                }, [&]() { slot0.release(); });
            }
        }
    }
    if (bank->has_append) {
        const bool use_append_shared =
            voice_qnn::kv_pair_append_uses_htp_shared() && append_htp_shared_enabled;
        if (use_append_shared) {
            try_init_htp_shared(*h->aux_session, true, sg.c_str(), "append",
                                &bank->append_shared_mem_info, &bank->append_shared_alloc);
        }
        const auto& a = bank->append_spec;
        size_t t1 = 0u, t2 = 0u, kv_new_cap = 0u, taps_cap = 0u;
        if (!checked_mul_size(a.layers, a.kv_heads, &t1) ||
            !checked_mul_size(t1, a.seq_len, &t2) ||
            !checked_mul_size(t2, a.head_dim, &kv_new_cap) ||
            !checked_mul_size(a.seq_len, a.taps_dim, &taps_cap)) {
            if (err_out) *err_out = "voice_accel_open_v3(" + sg + "): kv_pair append buffer overflow";
            return VOICE_ACCEL_ERR_INVALID;
        }
        OrtAllocator* append_buf_alloc = use_append_shared ? bank->append_shared_alloc : nullptr;
        bank->k_new_buf.assign_zero(append_buf_alloc, kv_new_cap);
        bank->v_new_buf.assign_zero(append_buf_alloc, kv_new_cap);
        bank->taps_f16_buf.assign_zero(append_buf_alloc, taps_cap);
    }

    h->state = std::move(bank);
    h->static_batch = 1u;
    return VOICE_ACCEL_OK;
}

int32_t run_kv_pair_stateful(
    QnnPluginHandle*           h,
    const VoiceAccelRunParams* params,
    const VoiceTensorIn*       inputs,
    uint32_t                   n_in,
    const VoiceTensorOut*      outputs,
    uint32_t                   n_out
) {
    auto* bank_ptr = std::get_if<std::unique_ptr<KvPairState>>(&h->state);
    if (!bank_ptr || !*bank_ptr || params->batch_size != 1u || n_in != 2u) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: kv_pair requires batch=1, 2 inputs");
    }
    const uint32_t slot_id = voice_qnn::recurrent_slot_id(params->seq_pos);
    const uint32_t pos = voice_qnn::recurrent_seq_pos(params->seq_pos);
    if (slot_id >= voice_qnn::kRecurrentMaxSlots) {
        return set_handle_error(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: invalid kv_pair slot_id=" + std::to_string(slot_id));
    }

    const VoiceTensorIn *h_in = nullptr, *c_in = nullptr, *taps_in = nullptr, *rope_in = nullptr;
    for (uint32_t i = 0; i < n_in; ++i) {
        if (!inputs[i].name || !inputs[i].data) return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "NULL kv_pair input");
        const VoiceTensorIn** dst = nullptr;
        if (std::strcmp(inputs[i].name, "hidden_in") == 0) dst = &h_in;
        else if (std::strcmp(inputs[i].name, "ctrl_in") == 0) dst = &c_in;
        else if (std::strcmp(inputs[i].name, "taps_in") == 0) dst = &taps_in;
        else if (std::strcmp(inputs[i].name, "rope_in") == 0) dst = &rope_in;
        else return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "unknown kv_pair input");
        if (*dst) return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "duplicate kv_pair input");
        *dst = &inputs[i];
    }

    auto& bank = **bank_ptr;
    const auto& spec = bank.spec;
    const size_t kv_elems = spec.layers * spec.kv_heads * spec.max_seq * spec.head_dim;
    const OrtMemoryInfo* cpu_mi = static_cast<const OrtMemoryInfo*>(h->mem_info);

    auto ensure_slot = [&](KvPairSlot& slot, bool reset_zero) -> int32_t {
        if (!slot.ready) {
            try {
                voice_qnn::init_recurrent_slot_strong(&slot.ready, [&]() {
                    slot.k_buf.assign_zero(bank.shared_alloc, kv_elems);
                    slot.v_buf.assign_zero(bank.shared_alloc, kv_elems);
                    slot.valid_len = 0u;
                }, [&]() { slot.release(); });
            } catch (const std::exception& e) {
                return set_handle_error(h, VOICE_ACCEL_ERR_RUNTIME, e.what());
            } catch (...) {
                return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, "kv_pair slot alloc failed");
            }
        } else if (reset_zero) {
            slot.k_buf.zero();
            slot.v_buf.zero();
            slot.valid_len = 0u;
        }
        return VOICE_ACCEL_OK;
    };
    auto f16_tensor = [&](RecurrentBuf& buf, size_t elems, const int64_t* sh, size_t rank) {
        return Ort::Value::CreateTensor(buf.mem_info(bank.shared_mem_info, cpu_mi), buf.data(),
                                        elems * sizeof(uint16_t), sh, rank, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
    };
    const OrtMemoryInfo* append_mi =
        voice_qnn::kv_pair_append_uses_htp_shared() ? bank.append_shared_mem_info : nullptr;
    auto append_f16_tensor = [&](RecurrentBuf& buf, size_t elems, const int64_t* sh, size_t rank) {
        return Ort::Value::CreateTensor(buf.mem_info(append_mi, cpu_mi), buf.data(),
                                        elems * sizeof(uint16_t), sh, rank, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
    };

    if (h_in && c_in) {
        if (!voice_qnn::kv_pair_outputs_valid(false, outputs, n_out) ||
            !outputs[0].name || !outputs[0].data || std::strcmp(outputs[0].name, "hidden_out") != 0) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "kv_pair draft requires 1 output 'hidden_out'");
        }
        const VoiceTensorOut* h_out = &outputs[0];
        if (h_in->rank != 2u || c_in->rank != 2u || h_out->rank != 2u ||
            h_in->dims[0] != spec.seq_len || h_in->dims[1] != spec.hidden_dim ||
            c_in->dims[0] != spec.seq_len || c_in->dims[1] != spec.ctrl_dim ||
            h_out->dims[0] != spec.seq_len || h_out->dims[1] != spec.hidden_dim) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "kv_pair draft tensor shape mismatch");
        }
        const size_t h_elems = spec.seq_len * spec.hidden_dim;
        const size_t c_elems = spec.seq_len * spec.ctrl_dim;
        if (!all_finite(h_in->data, h_elems) || !all_finite(c_in->data, c_elems)) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "non-finite kv_pair draft input");
        }
        std::lock_guard<std::mutex> lock(h->run_mu);
        CallTimerGuard timer(h);
        auto& slot = bank.slots[slot_id];
        if (pos != slot.valid_len) {
            return set_handle_error(h, VOICE_ACCEL_ERR_INVALID, "kv_pair draft pos mismatch: got " + std::to_string(pos));
        }
        if (int32_t rc = ensure_slot(slot, false); rc != VOICE_ACCEL_OK) return rc;
        try {
            const std::array<int64_t, 2> sh_h{static_cast<int64_t>(spec.seq_len), static_cast<int64_t>(spec.hidden_dim)};
            const std::array<int64_t, 2> sh_c{static_cast<int64_t>(spec.seq_len), static_cast<int64_t>(spec.ctrl_dim)};
            const std::array<int64_t, 4> sh_kv{
                static_cast<int64_t>(spec.layers), static_cast<int64_t>(spec.kv_heads),
                static_cast<int64_t>(spec.max_seq), static_cast<int64_t>(spec.head_dim)};
            static constexpr const char* kInNames[4] = {"hidden_in", "ctrl_in", "k_in", "v_in"};
            static constexpr const char* kOutNames[1] = {"hidden_out"};
            std::array<Ort::Value, 4> in_vals{
                Ort::Value::CreateTensor<float>(h->mem_info, const_cast<float*>(h_in->data), h_elems, sh_h.data(), 2),
                Ort::Value::CreateTensor<float>(h->mem_info, const_cast<float*>(c_in->data), c_elems, sh_c.data(), 2),
                f16_tensor(slot.k_buf, kv_elems, sh_kv.data(), 4),
                f16_tensor(slot.v_buf, kv_elems, sh_kv.data(), 4),
            };
            std::array<Ort::Value, 1> out_vals{
                Ort::Value::CreateTensor<float>(h->mem_info, h_out->data, h_elems, sh_h.data(), 2)
            };
            ++h->primary_calls;
            bool used_ovr = false;
            const auto run_t0 = SteadyClock::now();
            h->session->Run(select_run_opts(h, h->session_last_perf_hint, params->perf_hint, &used_ovr),
                            kInNames, in_vals.data(), 4, kOutNames, out_vals.data(), 1);
            timer.record_run_role(0u, params->perf_hint, used_ovr, run_t0, SteadyClock::now());
            h->session_last_perf_hint = params->perf_hint;
            if (!all_finite(h_out->data, h_elems)) {
                return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, "non-finite kv_pair hidden_out");
            }
            clear_handle_error(h);
            return VOICE_ACCEL_OK;
        } catch (const std::exception& e) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, e.what());
        } catch (...) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, "unknown kv_pair draft exception");
        }
    }

    if (taps_in && rope_in) {
        if (!bank.has_append || !h->aux_session) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_UNSUP, "kv_pair append sibling not loaded");
        }
        if (!voice_qnn::kv_pair_outputs_valid(true, outputs, n_out)) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "kv_pair append expects n_out=0");
        }
        const auto& a = bank.append_spec;
        if (taps_in->rank != 2u || rope_in->rank != 2u ||
            taps_in->dims[0] != a.seq_len || taps_in->dims[1] != a.taps_dim ||
            rope_in->dims[0] != a.seq_len || rope_in->dims[1] != a.head_dim) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "kv_pair append tensor shape mismatch");
        }
        if (static_cast<size_t>(pos) > spec.max_seq - a.seq_len) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "kv_pair append pos+n exceeds max_seq");
        }
        const size_t taps_elems = a.seq_len * a.taps_dim;
        const size_t rope_elems = a.seq_len * a.head_dim;
        if (!all_finite(taps_in->data, taps_elems) || !all_finite(rope_in->data, rope_elems)) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "non-finite kv_pair append input");
        }
        std::lock_guard<std::mutex> lock(h->run_mu);
        CallTimerGuard timer(h);
        auto& slot = bank.slots[slot_id];
        if (!voice_qnn::recurrent_pos_contiguous(pos, slot.valid_len)) {
            return set_handle_error(h, VOICE_ACCEL_ERR_INVALID, "non-contiguous kv_pair append pos=" + std::to_string(pos));
        }
        if (int32_t rc = ensure_slot(slot, false); rc != VOICE_ACCEL_OK) return rc;
        try {
            if (!voice_qnn::convert_f32_to_f16_checked(taps_in->data, bank.taps_f16_buf.data(), taps_elems)) {
                return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "kv_pair append taps_in overflows FP16");
            }
            const std::array<int64_t, 2> sh_t{static_cast<int64_t>(a.seq_len), static_cast<int64_t>(a.taps_dim)};
            const std::array<int64_t, 2> sh_r{static_cast<int64_t>(a.seq_len), static_cast<int64_t>(a.head_dim)};
            const std::array<int64_t, 4> sh_kn{
                static_cast<int64_t>(a.layers), static_cast<int64_t>(a.kv_heads),
                static_cast<int64_t>(a.seq_len), static_cast<int64_t>(a.head_dim)};
            const size_t kv_new_elems = a.layers * a.kv_heads * a.seq_len * a.head_dim;
            static constexpr const char* kInNames[2] = {"taps_in", "rope_in"};
            static constexpr const char* kOutNames[2] = {"k_new", "v_new"};
            std::array<Ort::Value, 2> in_vals{
                append_f16_tensor(bank.taps_f16_buf, taps_elems, sh_t.data(), 2),
                Ort::Value::CreateTensor<float>(h->mem_info, const_cast<float*>(rope_in->data), rope_elems, sh_r.data(), 2),
            };
            std::array<Ort::Value, 2> out_vals{
                append_f16_tensor(bank.k_new_buf, kv_new_elems, sh_kn.data(), 4),
                append_f16_tensor(bank.v_new_buf, kv_new_elems, sh_kn.data(), 4),
            };
            ++h->aux_calls;
            bool used_ovr = false;
            const auto run_t0 = SteadyClock::now();
            h->aux_session->Run(select_run_opts(h, h->aux_last_perf_hint, params->perf_hint, &used_ovr),
                                kInNames, in_vals.data(), 2, kOutNames, out_vals.data(), 2);
            timer.record_run_role(2u, params->perf_hint, used_ovr, run_t0, SteadyClock::now());
            h->aux_last_perf_hint = params->perf_hint;
            if (!voice_qnn::try_commit_kv_pair_append_step(
                    &slot.valid_len, pos, static_cast<uint32_t>(a.seq_len),
                    bank.k_new_buf.data(), bank.v_new_buf.data(), kv_new_elems)) {
                return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, "non-finite kv_pair append k_new/v_new");
            }
            if (pos == 0u) {
                slot.k_buf.zero();
                slot.v_buf.zero();
            }
            const size_t row_u16 = a.seq_len * a.head_dim;
            const size_t rows = a.layers * a.kv_heads;
            for (size_t r = 0; r < rows; ++r) {
                const size_t src_off = r * row_u16;
                const size_t dst_off = (r * spec.max_seq + pos) * a.head_dim;
                std::memcpy(slot.k_buf.data() + dst_off, bank.k_new_buf.data() + src_off, row_u16 * sizeof(uint16_t));
                std::memcpy(slot.v_buf.data() + dst_off, bank.v_new_buf.data() + src_off, row_u16 * sizeof(uint16_t));
            }
            clear_handle_error(h);
            return VOICE_ACCEL_OK;
        } catch (const std::exception& e) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, e.what());
        } catch (...) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, "unknown kv_pair append exception");
        }
    }

    return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "invalid kv_pair input pair");
}

}  // namespace voice_qnn_plugin
