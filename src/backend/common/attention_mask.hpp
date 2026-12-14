#pragma once
/// @file attention_mask.hpp
/// @brief Host-side resolution of the attention inputs' masks, per-batch key
///        runs and query-row positions — what the CPU routes and the CUDA
///        launch front end derive from the call's views.
///
/// Two mask inputs fold into the score row before the softmax:
///   attention_bias     float additive, rank 2 [Sq, Sk] shared by every batch
///                      and head, or rank 4 [B|1, H|1, Sq, Sk] (extent 1
///                      broadcasts), matching onnxruntime.
///   key_padding_mask   int32, nonzero = keep (onnxruntime's MHA form); a padded
///                      key takes cfg.mask_filter_value. Rank 1 [B] is a length
///                      vector instead, which resolve_run_lengths reads.
///
/// Per-batch run lengths come from seqlens_k first, else that rank-1
/// key_padding_mask. The scalar formulas built on these values live in
/// attention_window.hpp, so the host front end and the device kernels read the
/// same semantics.

#include "backend/common/attention_config.hpp"
#include "backend/common/attention_geometry.hpp"
#include "backend/common/attention_window.hpp"
#include "nnops/core/tensor_view.hpp"

#include <cstdint>
#include <span>

namespace nnops::backend {

struct MaskView {
    const void* bias = nullptr; ///< T additive attention_bias
    int64_t bias_b = 0, bias_h = 0, bias_row = 0;
    const int32_t* keep = nullptr; ///< int32 key_padding_mask, nonzero = keep
    int64_t keep_b = 0, keep_h = 0, keep_row = 0;
    float filter = -10000.0f;

    bool any() const noexcept { return bias != nullptr || keep != nullptr; }
};

inline int64_t mask_offset(int64_t b, int64_t h, int64_t i, int64_t b_step, int64_t h_step,
                           int64_t row_step)
{
    return b * b_step + h * h_step + i * row_step;
}

inline MaskView resolve_mask(const AttentionConfig& cfg, std::span<const TensorView> inputs)
{
    MaskView m;
    m.filter = cfg.mask_filter_value;
    if (slot_present(cfg, cfg.bias_slot, inputs)) {
        const auto& v = inputs[static_cast<size_t>(cfg.bias_slot)];
        m.bias = v.ptr<char>();
        if (v.rank() == 2) {
            // One row per query row, shared by every batch and head.
            m.bias_row = v.stride_elems(0);
        } else {
            m.bias_b = v.shape(0) == 1 ? 0 : v.stride_elems(0);
            m.bias_h = v.shape(1) == 1 ? 0 : v.stride_elems(1);
            m.bias_row = v.stride_elems(2);
        }
    }
    if (slot_present(cfg, cfg.kpm_slot, inputs) &&
        inputs[static_cast<size_t>(cfg.kpm_slot)].rank() >= 2) {
        const auto& v = inputs[static_cast<size_t>(cfg.kpm_slot)];
        m.keep = v.ptr<int32_t>();
        m.keep_b = v.stride_elems(0);
        // A [B, Sk] mask is the same row for every query row of the batch.
        m.keep_row = v.rank() == 3 ? v.stride_elems(1) : 0;
    }
    return m;
}

/// A mask is present only when a view carries data: a [B] key_padding_mask is a
/// length vector, not a mask.
inline bool has_mask_input(const AttentionConfig& cfg, std::span<const TensorView> inputs)
{
    return resolve_mask(cfg, inputs).any();
}

/// The per-batch key-run source: seqlens_k first, else a rank-1
/// key_padding_mask. `ptr == nullptr` means every batch spans the full run.
struct RunLengths {
    const int32_t* ptr = nullptr;
    bool plus_one = true; ///< entries hold the last valid key index (T-1)
};

inline RunLengths resolve_run_lengths(const AttentionConfig& cfg,
                                      std::span<const TensorView> inputs)
{
    RunLengths r;
    if (slot_present(cfg, cfg.seqlens_slot, inputs)) {
        r.plus_one = !cfg.seqlens_is_length;
        r.ptr = inputs[static_cast<size_t>(cfg.seqlens_slot)].ptr<int32_t>();
        return r;
    }
    if (slot_present(cfg, cfg.kpm_slot, inputs) &&
        inputs[static_cast<size_t>(cfg.kpm_slot)].rank() == 1) {
        r.plus_one = false;
        r.ptr = inputs[static_cast<size_t>(cfg.kpm_slot)].ptr<int32_t>();
        return r;
    }
    return r;
}

/// The absolute position of query row 0 for one batch: the explicit per-batch
/// vector (int64 [B]), else the operator's scalar, else -1 — the bottom-right
/// default (run - Sq), resolved by the callers.
inline int64_t batch_pos0(const AttentionConfig& cfg, std::span<const TensorView> inputs,
                          int64_t b)
{
    if (slot_present(cfg, cfg.pos_ids_slot, inputs)) {
        return inputs[static_cast<size_t>(cfg.pos_ids_slot)].ptr<int64_t>()[b];
    }
    return cfg.position_offset;
}

// ---- config-bound wrappers over attention_window.hpp ----------------------

/// Exclusive end of query row @p i's valid key range (see attention_window.hpp).
inline int64_t causal_limit(const AttentionConfig& cfg, int64_t pos0, int64_t i, int64_t Sq,
                            int64_t run)
{
    return attention_causal_limit(cfg.causal, attention_q0(pos0, run, Sq), i, run);
}

/// Inclusive start of query row @p i's window (see attention_window.hpp).
inline int64_t key_lo(const AttentionConfig& cfg, int64_t pos0, int64_t i, int64_t Sq,
                      int64_t run)
{
    return attention_key_lo(cfg.causal, cfg.window, attention_q0(pos0, run, Sq), i, run);
}

/// Keys [0, sink) visible to every row regardless of the window.
inline int64_t sink_prefix(const AttentionConfig& cfg, int64_t run)
{
    return attention_sink_prefix(cfg.window, cfg.sink_tokens, run);
}

} // namespace nnops::backend
