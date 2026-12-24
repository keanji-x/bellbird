// ExecMode::Stateless executor for static float32 ONNX graphs (incl. optional .pf16 / .v8 siblings).

#include "plugin_internal.h"

namespace voice_qnn_plugin {

namespace {

bool setup_stateless_buffers(
    const Ort::MemoryInfo&            cpu_mem_info,
    const OrtMemoryInfo*              shared_mem_info,
    OrtAllocator*                     shared_alloc,
    const std::string&                sg,
    const char*                       role,
    const voice_qnn::StatelessPlan&   plan,
    std::vector<voice_qnn::FloatBuf>& in_bufs,
    std::vector<const char*>&         in_names,
    std::vector<Ort::Value>&          in_tensors,
    std::vector<voice_qnn::FloatBuf>& out_bufs,
    std::vector<const char*>&         out_names,
    std::vector<Ort::Value>&          out_tensors
) {
    const size_t n_in = plan.inputs.size();
    const size_t n_out = plan.outputs.size();
    const auto alloc_ops = make_ort_float_alloc_ops(shared_alloc);

    auto alloc_all = [&](bool use_shared) -> bool {
        in_bufs.clear();
        out_bufs.clear();
        in_bufs.resize(n_in);
        out_bufs.resize(n_out);
        for (size_t i = 0; i < n_in; ++i) {
            if (use_shared) {
                if (!in_bufs[i].try_assign_shared(alloc_ops, plan.inputs[i].numel, 0.0f)) {
                    return false;
                }
            } else {
                in_bufs[i].assign_cpu(plan.inputs[i].numel, 0.0f);
            }
        }
        for (size_t i = 0; i < n_out; ++i) {
            if (use_shared) {
                if (!out_bufs[i].try_assign_shared(alloc_ops, plan.outputs[i].numel, 0.0f)) {
                    return false;
                }
            } else {
                out_bufs[i].assign_cpu(plan.outputs[i].numel, 0.0f);
            }
        }
        return true;
    };

    bool uses_shared = false;
    if (shared_mem_info != nullptr && alloc_ops.valid()) {
        if (alloc_all(/*use_shared=*/true)) {
            uses_shared = true;
        } else {
            VOICE_QNN_LOGW("%s: QnnHtpShared stateless buffer allocation failed (%s); falling back to CPU buffers",
                           sg.c_str(), role);
            alloc_all(/*use_shared=*/false);
        }
    } else {
        alloc_all(/*use_shared=*/false);
    }

    const OrtMemoryInfo* bind_mi =
        uses_shared ? shared_mem_info : static_cast<const OrtMemoryInfo*>(cpu_mem_info);

    in_names.resize(n_in);
    in_tensors.clear();
    in_tensors.reserve(n_in);
    for (size_t i = 0; i < n_in; ++i) {
        const auto& slot = plan.inputs[i];
        in_names[i] = slot.name.c_str();
        in_tensors.push_back(Ort::Value::CreateTensor<float>(
            bind_mi,
            in_bufs[i].data(),
            in_bufs[i].size(),
            slot.shape.data(),
            slot.shape.size()));
    }
    out_names.resize(n_out);
    out_tensors.clear();
    out_tensors.reserve(n_out);
    for (size_t i = 0; i < n_out; ++i) {
        const auto& slot = plan.outputs[i];
        out_names[i] = slot.name.c_str();
        out_tensors.push_back(Ort::Value::CreateTensor<float>(
            bind_mi,
            out_bufs[i].data(),
            out_bufs[i].size(),
            slot.shape.data(),
            slot.shape.size()));
    }
    return uses_shared;
}

}  // namespace

int32_t init_stateless_executor(
    QnnPluginHandle*                          h,
    const std::vector<voice_qnn::TensorDesc>& in_descs,
    const std::vector<voice_qnn::TensorDesc>& out_descs,
    bool                                      aux_is_v8,
    bool                                      htp_shared_enabled,
    std::string*                              err_out
) {
    if (!aux_is_v8) h->aux_session.reset();

    auto st = std::make_unique<StatelessState>();
    std::string plan_err;
    if (!voice_qnn::build_stateless_plan(in_descs, out_descs, kMaxBatch, &st->plan, &plan_err)) {
        if (err_out) *err_out = "voice_accel_open_v3(" + h->subgraph_id + "): " + plan_err;
        return VOICE_ACCEL_ERR_INVALID;
    }
    h->static_batch = st->plan.static_batch;

    const bool primary_uses_shared =
        htp_shared_enabled && voice_qnn::stateless_plan_uses_htp_shared(st->plan);
    if (htp_shared_enabled && !primary_uses_shared) {
        VOICE_QNN_LOGI("%s: skipping QnnHtpShared for large stateless plan (primary); using CPU zero-copy",
                       h->subgraph_id.c_str());
    }
    try_init_htp_shared(*h->session, primary_uses_shared, h->subgraph_id.c_str(), "primary",
                        &st->shared_mem_info, &st->shared_alloc, /*allow_input_probe=*/true);
    st->uses_shared = setup_stateless_buffers(
        h->mem_info, st->shared_mem_info, st->shared_alloc,
        h->subgraph_id, "primary",
        st->plan,
        st->in_bufs, st->in_names, st->in_tensors,
        st->out_bufs, st->out_names, st->out_tensors);
    if (!st->uses_shared) release_htp_shared(st->shared_mem_info, st->shared_alloc);

    size_t max_in_slots = st->plan.inputs.size();
    size_t max_out_slots = st->plan.outputs.size();

    auto try_bind_alt = [&](Ort::Session* sess, uint32_t* perf_ptr, const char* label) -> bool {
        if (!sess) return false;
        try {
            std::vector<voice_qnn::TensorDesc> alt_in_descs, alt_out_descs;
            reflect_session_io(*sess, &alt_in_descs, &alt_out_descs);
            auto alt = std::make_unique<StatelessAlt>();
            std::string alt_err;
            if (!voice_qnn::build_stateless_plan(
                    alt_in_descs, alt_out_descs, kMaxBatch, &alt->plan, &alt_err)) {
                VOICE_QNN_LOGW("%s: ignoring incompatible stateless %s sibling (%s)",
                               h->subgraph_id.c_str(), label, alt_err.c_str());
                return false;
            }
            alt->session = sess;
            alt->last_perf_hint = perf_ptr;
            const bool alt_uses_shared =
                htp_shared_enabled && voice_qnn::stateless_plan_uses_htp_shared(alt->plan);
            if (htp_shared_enabled && !alt_uses_shared) {
                VOICE_QNN_LOGI("%s: skipping QnnHtpShared for large stateless plan (%s); using CPU zero-copy",
                               h->subgraph_id.c_str(), label);
            }
            try_init_htp_shared(*sess, alt_uses_shared, h->subgraph_id.c_str(), label,
                                &alt->shared_mem_info, &alt->shared_alloc, /*allow_input_probe=*/true);
            alt->uses_shared = setup_stateless_buffers(
                h->mem_info, alt->shared_mem_info, alt->shared_alloc,
                h->subgraph_id, label,
                alt->plan,
                alt->in_bufs, alt->in_names, alt->in_tensors,
                alt->out_bufs, alt->out_names, alt->out_tensors);
            if (!alt->uses_shared) release_htp_shared(alt->shared_mem_info, alt->shared_alloc);
            max_in_slots = std::max(max_in_slots, alt->plan.inputs.size());
            max_out_slots = std::max(max_out_slots, alt->plan.outputs.size());
            st->alts.push_back(std::move(alt));
            return true;
        } catch (...) {
            return false;
        }
    };

    if (h->lm_pf16_session != nullptr &&
        !try_bind_alt(h->lm_pf16_session.get(), &h->pf16_last_perf_hint, "pf16")) {
        clear_lm_pf16_state(h);
    }
    if (h->aux_session != nullptr &&
        !try_bind_alt(h->aux_session.get(), &h->aux_last_perf_hint, "v8")) {
        h->aux_session.reset();
    }

    st->plan_ptrs.reserve(1u + st->alts.size());
    st->plan_ptrs.push_back(&st->plan);
    for (const auto& alt : st->alts) {
        st->plan_ptrs.push_back(&alt->plan);
    }
    st->scratch_in_map.resize(max_in_slots);
    st->scratch_in_copy.resize(max_in_slots);
    st->scratch_out_map.resize(max_out_slots);
    st->scratch_out_copy.resize(max_out_slots);
    st->scratch_zc_in.reserve(max_in_slots);
    st->scratch_zc_out.reserve(max_out_slots);

    h->state = std::move(st);
    return VOICE_ACCEL_OK;
}

int32_t run_stateless(
    QnnPluginHandle*           h,
    const VoiceAccelRunParams* params,
    const VoiceTensorIn*       inputs,
    uint32_t                   n_in,
    const VoiceTensorOut*      outputs,
    uint32_t                   n_out
) {
    auto* st_ptr = std::get_if<std::unique_ptr<StatelessState>>(&h->state);
    if (!st_ptr || !*st_ptr) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: stateless state missing");
    }
    auto& st = **st_ptr;

    if (params->seq_pos != 0u) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3(" + h->subgraph_id + "): stateless graph requires seq_pos=0");
    }
    uint32_t max_b = st.plan.static_batch;
    for (const auto& alt : st.alts) {
        max_b = std::max(max_b, alt->plan.static_batch);
    }
    const uint32_t B = params->batch_size;
    if (B == 0u || B > max_b) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_UNSUP,
            "voice_accel_run_v3(" + h->subgraph_id + "): batch_size=" + std::to_string(B) +
                " unsupported (allowed 1.." + std::to_string(max_b) + ")");
    }
    if (params->perf_hint >= h->run_opts_by_perf.size()) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3: invalid perf_hint=" + std::to_string(params->perf_hint));
    }

    std::lock_guard<std::mutex> lock(h->run_mu);
    CallTimerGuard timer(h);

    std::string match_err;
    const size_t plan_idx = voice_qnn::select_stateless_plan_index(
        st.plan_ptrs.data(), st.plan_ptrs.size(), B,
        inputs, n_in, outputs, n_out,
        st.scratch_in_map.data(), st.scratch_out_map.data(),
        st.scratch_in_copy.data(), st.scratch_out_copy.data(),
        &match_err);
    if (plan_idx >= st.plan_ptrs.size()) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3(" + h->subgraph_id + "): " + match_err);
    }

    const voice_qnn::StatelessPlan* active_plan = &st.plan;
    Ort::Session* active_session = h->session.get();
    uint32_t* active_last_perf_ptr = &h->session_last_perf_hint;
    bool* active_uses_shared_ptr = &st.uses_shared;
    OrtMemoryInfo** active_shared_mi_ptr = &st.shared_mem_info;
    OrtAllocator** active_shared_alloc_ptr = &st.shared_alloc;
    const char* active_role = "primary";
    auto* active_in_bufs = &st.in_bufs;
    auto* active_out_bufs = &st.out_bufs;
    auto* active_in_names = &st.in_names;
    auto* active_out_names = &st.out_names;
    auto* active_in_tensors = &st.in_tensors;
    auto* active_out_tensors = &st.out_tensors;
    if (plan_idx > 0u) {
        auto& alt = *st.alts[plan_idx - 1u];
        active_plan = &alt.plan;
        active_session = alt.session;
        active_last_perf_ptr = alt.last_perf_hint;
        active_uses_shared_ptr = &alt.uses_shared;
        active_shared_mi_ptr = &alt.shared_mem_info;
        active_shared_alloc_ptr = &alt.shared_alloc;
        active_role = (alt.session == h->lm_pf16_session.get()) ? "pf16" : "v8";
        active_in_bufs = &alt.in_bufs;
        active_out_bufs = &alt.out_bufs;
        active_in_names = &alt.in_names;
        active_out_names = &alt.out_names;
        active_in_tensors = &alt.in_tensors;
        active_out_tensors = &alt.out_tensors;
    }

    bool active_uses_shared = *active_uses_shared_ptr;
    const size_t n_slots_in = active_plan->inputs.size();
    const size_t n_slots_out = active_plan->outputs.size();
    // Compute CPU zero-copy eligibility independently of `active_uses_shared` so a
    // runtime QnnHtpShared `memRegister` (8003) fallback can switch straight to zero-copy.
    bool can_zero_copy = true;
    for (size_t s = 0; s < n_slots_in; ++s) {
        const VoiceTensorIn& caller = inputs[st.scratch_in_map[s]];
        const size_t copy_n = st.scratch_in_copy[s];
        if (!all_finite(caller.data, copy_n)) {
            return set_handle_error(
                h, VOICE_ACCEL_ERR_INVALID,
                "voice_accel_run_v3(" + h->subgraph_id + "): non-finite input tensor element");
        }
        if (copy_n != active_plan->inputs[s].numel) {
            can_zero_copy = false;
        }
    }
    for (size_t s = 0; s < n_slots_out; ++s) {
        if (st.scratch_out_copy[s] != active_plan->outputs[s].numel) {
            can_zero_copy = false;
        }
    }
    // Disallow aliasing between caller input and output slices in zero-copy mode.
    if (can_zero_copy) {
        for (size_t si = 0; si < n_slots_in && can_zero_copy; ++si) {
            const float* in_lo = inputs[st.scratch_in_map[si]].data;
            const float* in_hi = in_lo + st.scratch_in_copy[si];
            for (size_t so = 0; so < n_slots_out; ++so) {
                const float* out_lo = outputs[st.scratch_out_map[so]].data;
                const float* out_hi = out_lo + st.scratch_out_copy[so];
                if (in_lo < out_hi && out_lo < in_hi) {
                    can_zero_copy = false;
                    break;
                }
            }
        }
    }
    const bool started_shared = active_uses_shared;

    try {
        uint32_t& active_last_perf = *active_last_perf_ptr;
        bool used_ovr = false;
        const Ort::RunOptions& run_opts = select_run_opts(h, active_last_perf, params->perf_hint, &used_ovr);
        const size_t role_idx = (active_session == h->session.get()) ? 0u
                              : (active_session == h->lm_pf16_session.get()) ? 1u
                              : 2u;

        auto record_session_call = [&]() noexcept {
            if (active_session == h->session.get()) ++h->primary_calls;
            else if (active_session == h->lm_pf16_session.get()) ++h->pf_calls;
            else ++h->aux_calls;
        };

        auto ensure_cpu_staged_buffers = [&]() {
            if (active_in_bufs->size() == n_slots_in &&
                active_out_bufs->size() == n_slots_out &&
                active_in_tensors->size() == n_slots_in &&
                active_out_tensors->size() == n_slots_out) {
                return;
            }
            struct ClearOnThrowGuard {
                std::vector<Ort::Value>* in_t;
                std::vector<Ort::Value>* out_t;
                std::vector<voice_qnn::FloatBuf>* in_b;
                std::vector<voice_qnn::FloatBuf>* out_b;
                bool active = true;
                ~ClearOnThrowGuard() noexcept {
                    if (!active) return;
                    in_t->clear();
                    out_t->clear();
                    in_b->clear();
                    out_b->clear();
                }
            } clear_guard{active_in_tensors, active_out_tensors, active_in_bufs, active_out_bufs};
            (void)setup_stateless_buffers(
                h->mem_info,
                /*shared_mem_info=*/nullptr,
                /*shared_alloc=*/nullptr,
                h->subgraph_id,
                active_role,
                *active_plan,
                *active_in_bufs, *active_in_names, *active_in_tensors,
                *active_out_bufs, *active_out_names, *active_out_tensors);
            clear_guard.active = false;
        };

        auto run_zero_copy = [&]() -> int32_t {
            struct ZeroCopyClearGuard {
                std::vector<Ort::Value>& in;
                std::vector<Ort::Value>& out;
                ~ZeroCopyClearGuard() {
                    in.clear();
                    out.clear();
                }
            };
            st.scratch_zc_in.clear();
            st.scratch_zc_out.clear();
            ZeroCopyClearGuard zc_guard{st.scratch_zc_in, st.scratch_zc_out};
            for (size_t s = 0; s < n_slots_in; ++s) {
                const VoiceTensorIn& caller = inputs[st.scratch_in_map[s]];
                const auto& slot = active_plan->inputs[s];
                st.scratch_zc_in.push_back(Ort::Value::CreateTensor<float>(
                    h->mem_info,
                    const_cast<float*>(caller.data),
                    slot.numel,
                    slot.shape.data(),
                    slot.shape.size()));
            }
            for (size_t s = 0; s < n_slots_out; ++s) {
                const VoiceTensorOut& caller = outputs[st.scratch_out_map[s]];
                const auto& slot = active_plan->outputs[s];
                // On a retry the caller's output may still contain an earlier
                // result. Ordinary zero-copy callers need no extra memory pass.
                if (started_shared) voice_qnn::invalidate_stateless_output(caller.data, slot.numel);
                st.scratch_zc_out.push_back(Ort::Value::CreateTensor<float>(
                    h->mem_info,
                    caller.data,
                    slot.numel,
                    slot.shape.data(),
                    slot.shape.size()));
            }
            record_session_call();
            const auto run_t0 = SteadyClock::now();
            active_session->Run(
                run_opts,
                active_in_names->data(),
                st.scratch_zc_in.data(),
                st.scratch_zc_in.size(),
                active_out_names->data(),
                st.scratch_zc_out.data(),
                st.scratch_zc_out.size());
            timer.record_run_role(role_idx, params->perf_hint, used_ovr, run_t0, SteadyClock::now());
            active_last_perf = params->perf_hint;
            for (size_t s = 0; s < n_slots_out; ++s) {
                const VoiceTensorOut& caller = outputs[st.scratch_out_map[s]];
                const size_t copy_n = st.scratch_out_copy[s];
                if (!all_finite(caller.data, copy_n)) {
                    return set_handle_error(
                        h, VOICE_ACCEL_ERR_RUNTIME,
                        "voice_accel_run_v3(" + h->subgraph_id +
                            "): non-finite stateless output tensor element");
                }
            }
            clear_handle_error(h);
            return VOICE_ACCEL_OK;
        };

        auto run_staged = [&]() -> int32_t {
            for (size_t s = 0; s < n_slots_in; ++s) {
                const VoiceTensorIn& caller = inputs[st.scratch_in_map[s]];
                const size_t copy_n = st.scratch_in_copy[s];
                auto& dst = (*active_in_bufs)[s];
                if (copy_n > 0u) {
                    std::memcpy(dst.data(), caller.data, copy_n * sizeof(float));
                }
                if (copy_n < dst.size()) {
                    std::fill(dst.begin() + static_cast<std::ptrdiff_t>(copy_n), dst.end(), 0.0f);
                }
            }
            for (size_t s = 0; s < n_slots_out; ++s) {
                voice_qnn::invalidate_stateless_output((*active_out_bufs)[s].data(), st.scratch_out_copy[s]);
            }
            record_session_call();
            const auto run_t0 = SteadyClock::now();
            active_session->Run(
                run_opts,
                active_in_names->data(),
                active_in_tensors->data(),
                active_in_tensors->size(),
                active_out_names->data(),
                active_out_tensors->data(),
                active_out_tensors->size());
            timer.record_run_role(role_idx, params->perf_hint, used_ovr, run_t0, SteadyClock::now());
            active_last_perf = params->perf_hint;

            for (size_t s = 0; s < n_slots_out; ++s) {
                const size_t copy_n = st.scratch_out_copy[s];
                if (!all_finite((*active_out_bufs)[s].data(), copy_n)) {
                    return set_handle_error(
                        h, VOICE_ACCEL_ERR_RUNTIME,
                        "voice_accel_run_v3(" + h->subgraph_id +
                            "): non-finite stateless output tensor element");
                }
            }
            for (size_t s = 0; s < n_slots_out; ++s) {
                const VoiceTensorOut& caller = outputs[st.scratch_out_map[s]];
                const size_t copy_n = st.scratch_out_copy[s];
                if (copy_n > 0u) {
                    std::memcpy(caller.data, (*active_out_bufs)[s].data(),
                                copy_n * sizeof(float));
                }
            }
            clear_handle_error(h);
            return VOICE_ACCEL_OK;
        };

        auto downgrade_active_io = [&]() noexcept {
            VOICE_QNN_LOGW("%s role=%s memRegister failed; retry=1 io=%s backend=qnn-htp-v%u",
                           h->subgraph_id.c_str(), active_role, can_zero_copy ? "plain_zero_copy" : "plain_staged",
                           static_cast<unsigned>(h->hexagon_arch));
            flush_all_role_stats_locked(h);
            h->role_htp_shared[role_idx] = "fallback";
            if (role_idx == 0u) h->htp_shared_perf = "fallback";
            // Strict teardown order: Ort::Value -> FloatBuf -> shared_alloc/shared_mem_info.
            *active_uses_shared_ptr = false;
            active_uses_shared = false;
            active_in_tensors->clear();
            active_out_tensors->clear();
            active_in_bufs->clear();
            active_out_bufs->clear();
            release_htp_shared(*active_shared_mi_ptr, *active_shared_alloc_ptr);
        };

        return voice_qnn::run_stateless_with_io_fallback(
            started_shared,
            [&]() -> int32_t {
                if (!active_uses_shared) {
                    if (can_zero_copy) return run_zero_copy();
                    ensure_cpu_staged_buffers();
                }
                return run_staged();
            },
            downgrade_active_io);
    } catch (const std::exception& e) {
        VOICE_QNN_LOGW("%s role=%s run failed, retry=%d, shared_io=%d",
                       h->subgraph_id.c_str(), active_role, started_shared && !active_uses_shared,
                       active_uses_shared);
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, e.what());
    } catch (...) {
        return set_handle_error_cstr(
            h, VOICE_ACCEL_ERR_RUNTIME, "voice_accel_run_v3: unknown stateless exception");
    }
}

}  // namespace voice_qnn_plugin
