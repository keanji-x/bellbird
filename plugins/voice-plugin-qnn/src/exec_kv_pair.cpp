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
        if (h->append_sessions.empty()) {
            if (err_out) *err_out = "voice_accel_open_v3(" + sg + "): mandatory append sessions missing";
            return VOICE_ACCEL_ERR_RUNTIME;
        }
        std::string a_err;
        try {
            bank->append_entries.reserve(h->append_sessions.size());
            for (const auto& sess : h->append_sessions) {
                if (sess == nullptr) {
                    if (err_out) *err_out = "voice_accel_open_v3(" + sg + "): null kv_pair append session";
                    return VOICE_ACCEL_ERR_RUNTIME;
                }
                std::vector<voice_qnn::TensorDesc> a_in_descs;
                std::vector<voice_qnn::TensorDesc> a_out_descs;
                reflect_session_io(*sess, &a_in_descs, &a_out_descs);
                voice_qnn::KvPairAppendSpec a_spec;
                if (!voice_qnn::infer_kv_pair_append_spec(bank->spec, a_in_descs, a_out_descs, &a_spec, &a_err)) {
                    VOICE_QNN_LOGW("%s: invalid kv_pair append session (%s)", sg.c_str(), a_err.c_str());
                    if (err_out) *err_out = "voice_accel_open_v3(" + sg + "): " + a_err;
                    return VOICE_ACCEL_ERR_INVALID;
                }
                bank->append_entries.push_back(KvPairAppendEntry{a_spec.seq_len, sess.get(), a_spec, 0xFFu});
            }
            std::sort(
                bank->append_entries.begin(),
                bank->append_entries.end(),
                [](const KvPairAppendEntry& lhs, const KvPairAppendEntry& rhs) {
                    return lhs.seq_len < rhs.seq_len;
                });
            const auto& base = bank->append_entries.front().spec;
            bank->append_sorted_seqs.reserve(bank->append_entries.size());
            for (size_t i = 0u; i < bank->append_entries.size(); ++i) {
                const auto& cur = bank->append_entries[i].spec;
                if (i > 0u && bank->append_entries[i - 1u].seq_len == cur.seq_len) {
                    if (err_out) *err_out = "voice_accel_open_v3(" + sg + "): duplicate kv_pair append seq_len=" +
                                            std::to_string(cur.seq_len);
                    return VOICE_ACCEL_ERR_INVALID;
                }
                if (cur.layers != base.layers || cur.kv_heads != base.kv_heads ||
                    cur.head_dim != base.head_dim || cur.taps_dim != base.taps_dim) {
                    if (err_out) *err_out = "voice_accel_open_v3(" + sg + "): kv_pair append sibling shape mismatch";
                    return VOICE_ACCEL_ERR_INVALID;
                }
                bank->append_sorted_seqs.push_back(cur.seq_len);
            }
            bank->append_spec = base;
            bank->max_append_seq = bank->append_entries.back().seq_len;
            bank->has_append = true;
        } catch (...) {
            VOICE_QNN_LOGW("%s: failed reflecting kv_pair append session", sg.c_str());
            if (err_out) *err_out = "voice_accel_open_v3(" + sg + "): failed reflecting kv_pair append session";
            return VOICE_ACCEL_ERR_RUNTIME;
        }
    } else {
        h->aux_session.reset();
        h->append_sessions.clear();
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
        if (use_append_shared && !h->append_sessions.empty()) {
            try_init_htp_shared(*h->append_sessions[0], true, sg.c_str(), "append",
                                &bank->append_shared_mem_info, &bank->append_shared_alloc);
        }
        const auto& a = bank->append_spec;
        const size_t max_s = bank->max_append_seq;
        size_t t1 = 0u, t2 = 0u, kv_new_cap = 0u, taps_cap = 0u, rope_cap = 0u;
        if (!checked_mul_size(a.layers, a.kv_heads, &t1) ||
            !checked_mul_size(t1, max_s, &t2) ||
            !checked_mul_size(t2, a.head_dim, &kv_new_cap) ||
            !checked_mul_size(max_s, a.taps_dim, &taps_cap) ||
            !checked_mul_size(max_s, a.head_dim, &rope_cap)) {
            if (err_out) *err_out = "voice_accel_open_v3(" + sg + "): kv_pair append buffer overflow";
            return VOICE_ACCEL_ERR_INVALID;
        }
        OrtAllocator* append_buf_alloc = use_append_shared ? bank->append_shared_alloc : nullptr;
        bank->k_new_buf.assign_zero(append_buf_alloc, kv_new_cap);
        bank->v_new_buf.assign_zero(append_buf_alloc, kv_new_cap);
        bank->taps_f16_buf.assign_zero(append_buf_alloc, taps_cap);
        bank->rope_stage_buf.assign(rope_cap, 0.0f);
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
        if (!bank.has_append || bank.append_entries.empty()) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_UNSUP, "kv_pair append sibling not loaded");
        }
        if (!voice_qnn::kv_pair_outputs_valid(true, outputs, n_out)) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "kv_pair append expects n_out=0");
        }
        const auto& a = bank.append_spec;
        if (taps_in->rank != 2u || rope_in->rank != 2u ||
            taps_in->dims[0] == 0u ||
            taps_in->dims[0] > bank.max_append_seq ||
            taps_in->dims[1] != a.taps_dim ||
            rope_in->dims[0] != taps_in->dims[0] ||
            rope_in->dims[1] != a.head_dim) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "kv_pair append tensor shape mismatch");
        }
        const size_t m = static_cast<size_t>(taps_in->dims[0]);
        if (m > spec.max_seq || static_cast<size_t>(pos) > spec.max_seq - m) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "kv_pair append pos+m exceeds max_seq");
        }
        const size_t entry_idx = voice_qnn::select_kv_pair_append_index(bank.append_sorted_seqs, m);
        if (entry_idx >= bank.append_entries.size() || bank.append_entries[entry_idx].session == nullptr) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "kv_pair append no matching sibling");
        }
        const size_t taps_valid_elems = m * a.taps_dim;
        const size_t rope_valid_elems = m * a.head_dim;
        if (!all_finite(taps_in->data, taps_valid_elems) || !all_finite(rope_in->data, rope_valid_elems)) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "non-finite kv_pair append input");
        }
        std::lock_guard<std::mutex> lock(h->run_mu);
        CallTimerGuard timer(h);
        auto& slot = bank.slots[slot_id];
        if (!voice_qnn::recurrent_pos_contiguous(pos, slot.valid_len)) {
            return set_handle_error(h, VOICE_ACCEL_ERR_INVALID, "non-contiguous kv_pair append pos=" + std::to_string(pos));
        }
        if (int32_t rc = ensure_slot(slot, false); rc != VOICE_ACCEL_OK) return rc;
        auto& entry = bank.append_entries[entry_idx];
        const size_t run_seq = entry.seq_len;
        const size_t taps_run_elems = run_seq * a.taps_dim;
        const size_t rope_run_elems = run_seq * a.head_dim;
        try {
            if (!voice_qnn::convert_f32_to_f16_checked(taps_in->data, bank.taps_f16_buf.data(), taps_valid_elems)) {
                return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "kv_pair append taps_in overflows FP16");
            }
            if (taps_run_elems > taps_valid_elems) {
                std::memset(
                    bank.taps_f16_buf.data() + taps_valid_elems,
                    0,
                    (taps_run_elems - taps_valid_elems) * sizeof(uint16_t));
            }
            float* rope_ptr = const_cast<float*>(rope_in->data);
            if (m < run_seq) {
                std::memcpy(bank.rope_stage_buf.data(), rope_in->data, rope_valid_elems * sizeof(float));
                std::memset(
                    bank.rope_stage_buf.data() + rope_valid_elems,
                    0,
                    (rope_run_elems - rope_valid_elems) * sizeof(float));
                rope_ptr = bank.rope_stage_buf.data();
            }
            const std::array<int64_t, 2> sh_t{static_cast<int64_t>(run_seq), static_cast<int64_t>(a.taps_dim)};
            const std::array<int64_t, 2> sh_r{static_cast<int64_t>(run_seq), static_cast<int64_t>(a.head_dim)};
            const std::array<int64_t, 4> sh_kn{
                static_cast<int64_t>(a.layers), static_cast<int64_t>(a.kv_heads),
                static_cast<int64_t>(run_seq), static_cast<int64_t>(a.head_dim)};
            const size_t kv_new_elems = a.layers * a.kv_heads * run_seq * a.head_dim;
            static constexpr const char* kInNames[2] = {"taps_in", "rope_in"};
            static constexpr const char* kOutNames[2] = {"k_new", "v_new"};
            std::array<Ort::Value, 2> in_vals{
                append_f16_tensor(bank.taps_f16_buf, taps_run_elems, sh_t.data(), 2),
                Ort::Value::CreateTensor<float>(h->mem_info, rope_ptr, rope_run_elems, sh_r.data(), 2),
            };
            std::array<Ort::Value, 2> out_vals{
                append_f16_tensor(bank.k_new_buf, kv_new_elems, sh_kn.data(), 4),
                append_f16_tensor(bank.v_new_buf, kv_new_elems, sh_kn.data(), 4),
            };
            ++h->aux_calls;
            bool used_ovr = false;
            const uint32_t last_perf = (entry.last_perf == 0xFFu)
                                           ? h->initial_perf_hint
                                           : static_cast<uint32_t>(entry.last_perf);
            const auto run_t0 = SteadyClock::now();
            entry.session->Run(select_run_opts(h, last_perf, params->perf_hint, &used_ovr),
                               kInNames, in_vals.data(), 2, kOutNames, out_vals.data(), 2);
            timer.record_run_role(2u, params->perf_hint, used_ovr, run_t0, SteadyClock::now());
            entry.last_perf = static_cast<uint8_t>(params->perf_hint);
            const size_t rows = a.layers * a.kv_heads;
            if (!voice_qnn::kv_pair_valid_rows_f16_finite(
                    bank.k_new_buf.data(), rows, run_seq, m, a.head_dim) ||
                !voice_qnn::kv_pair_valid_rows_f16_finite(
                    bank.v_new_buf.data(), rows, run_seq, m, a.head_dim)) {
                return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, "non-finite kv_pair append k_new/v_new");
            }
            if (pos == 0u) {
                slot.k_buf.zero();
                slot.v_buf.zero();
            }
            const size_t src_stride = run_seq * a.head_dim;
            const size_t dst_stride = spec.max_seq * a.head_dim;
            const size_t copy_u16 = m * a.head_dim;
            const size_t pos_off = static_cast<size_t>(pos) * a.head_dim;
            for (size_t r = 0; r < rows; ++r) {
                const size_t src_off = r * src_stride;
                const size_t dst_off = r * dst_stride + pos_off;
                std::memcpy(slot.k_buf.data() + dst_off, bank.k_new_buf.data() + src_off, copy_u16 * sizeof(uint16_t));
                std::memcpy(slot.v_buf.data() + dst_off, bank.v_new_buf.data() + src_off, copy_u16 * sizeof(uint16_t));
            }
            slot.valid_len = pos + static_cast<uint32_t>(m);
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
