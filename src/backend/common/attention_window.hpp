#pragma once
/// @file attention_window.hpp
/// @brief The scalar key-visibility semantics every attention route shares:
///        the batch's valid key run, the query-row position, the causal and
///        sliding-window bounds, the sink prefix and the visibility test.
///
/// The CPU routes and every CUDA kernel derive these numbers from the same
/// description (AttentionConfig on the host, the fields of AttnParams on the
/// device). Keeping the formulas here — device-callable, with no dependency on
/// TensorView or the operator headers — means the causal diagonal, the
/// bottom-right alignment and the window/sink exceptions are defined once
/// instead of once per kernel.
///
/// The visible key set of a query row is
///
///     [0, hi) ∩ ( [lo, run) ∪ [0, sink_n) )
///
/// where `hi` is the causal limit (the whole run when not causal), `lo` is the
/// sliding-window floor (0 without a causal window), and `sink_n` is the
/// StreamingLLM sink prefix that stays visible outside the window.

#include <cstdint>

#if defined(__CUDACC__)
#define NNOPS_ATTN_HD __host__ __device__ __forceinline__
#else
#define NNOPS_ATTN_HD inline
#endif

namespace nnops::backend {

/// The batch's valid key-run length: the prefix of the [past | new] run that
/// carries keys. `seqlens` is null when every batch spans the whole run;
/// `plus_one` selects onnxruntime's last-valid-index convention (T-1) over a
/// plain length. A non-positive entry is an empty run, and the result is
/// clamped to the run capacity `Sk`.
NNOPS_ATTN_HD int64_t run_length(const int32_t* seqlens, int64_t b, int64_t Sk,
                                 bool plus_one) noexcept
{
    if (seqlens == nullptr) {
        return Sk;
    }
    int64_t v = static_cast<int64_t>(seqlens[b]);
    if (plus_one) {
        ++v;
    }
    if (v <= 0) {
        return 0;
    }
    return v < Sk ? v : Sk;
}

/// Absolute position of a batch's query row 0: the explicit position when
/// given (>= 0), else the bottom-right alignment (run - Sq).
NNOPS_ATTN_HD int64_t attention_q0(int64_t pos0, int64_t run, int64_t Sq) noexcept
{
    return pos0 >= 0 ? pos0 : (run - Sq);
}

/// Exclusive end of query row @p row's visible prefix: the whole run when not
/// causal, else q0 + row + 1 clipped to [0, run].
NNOPS_ATTN_HD int64_t attention_causal_limit(bool causal, int64_t q0, int64_t row,
                                             int64_t run) noexcept
{
    if (!causal) {
        return run;
    }
    const int64_t lim = q0 + row + 1;
    if (lim < 0) {
        return 0;
    }
    return lim > run ? run : lim;
}

/// Inclusive start of query row @p row's sliding window: 0 without a causal
/// window, else q0 + row - window + 1 clipped to [0, run].
NNOPS_ATTN_HD int64_t attention_key_lo(bool causal, int64_t window, int64_t q0, int64_t row,
                                       int64_t run) noexcept
{
    if (window <= 0 || !causal) {
        return 0;
    }
    const int64_t lo = q0 + row - window + 1;
    if (lo <= 0) {
        return 0;
    }
    return lo > run ? run : lo;
}

/// Prefix of keys [0, sink_n) visible to every query row outside the window.
/// Only meaningful with a window: without one every key in [0, hi) is visible
/// already.
NNOPS_ATTN_HD int64_t attention_sink_prefix(int64_t window, int64_t sink_tokens,
                                            int64_t run) noexcept
{
    if (window <= 0 || sink_tokens <= 0) {
        return 0;
    }
    return sink_tokens < run ? sink_tokens : run;
}

/// Whether key @p j lies in a row's visible set [0, hi) ∩ ([lo, run) ∪
/// [0, sink_n)). The caller's `j` is tested against the row's bounds; `hi` is
/// already clamped to `run`.
NNOPS_ATTN_HD bool attention_key_visible(int64_t j, int64_t hi, int64_t lo,
                                         int64_t sink_n) noexcept
{
    return j < hi && (j >= lo || j < sink_n);
}

} // namespace nnops::backend
