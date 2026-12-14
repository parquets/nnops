#pragma once
/// @file recurrent_phase.hpp
/// @brief The phase decomposition of a recurrent layer's gate arithmetic,
///        shared by the CPU driver and the CUDA timeline.
///
/// RNN, LSTM and GRU differ only in how many gates a hidden unit has and how
/// those gates combine. A timestep's recurrent product H_{t-1}·R^T is split
/// into phases by data dependence: RNN, LSTM and a linear_before_reset GRU take
/// H_{t-1} for every gate in one pass, while a GRU without left-to-right reset
/// needs r before h~'s operand r⊙H_{t-1} exists, so it runs GruZr (z, r) then
/// GruH (h~). The phase's gate count, width and slice of the ONNX [G·H] gate
/// row are pure functions of the mode, the linear_before_reset flag and the
/// phase index — one definition for the CPU plan/packer/kernels and the CUDA
/// timeline, so the two cannot disagree on where a phase starts or how many
/// gates it carries.
///
/// Gate order per mode is ONNX's: RNN has the one activation gate; GRU is
/// z, r, h; LSTM is i, o, f, c.

#include "nnops/ops/recurrent.hpp"

#include <cstdint>

namespace nnops::backend {

/// One pass of a timestep's gate arithmetic.
///   Rnn     — the single RNN gate
///   Lstm    — i, o, f, c (all four)
///   GruAll  — z, r, h~ (linear_before_reset: all take H_{t-1})
///   GruZr   — z, r (GRU without lbr, first pass)
///   GruH    — h~ (GRU without lbr, second pass; consumes r⊙H_{t-1})
enum class PhaseKind : uint8_t {
    Rnn,
    Lstm,
    GruAll,
    GruZr,
    GruH
};

/// Gates (width in hidden units) one phase covers.
constexpr int64_t phase_gates(PhaseKind k) noexcept
{
    return k == PhaseKind::Rnn    ? 1 :
           k == PhaseKind::Lstm   ? 4 :
           k == PhaseKind::GruAll ? 3 :
           k == PhaseKind::GruZr  ? 2 :
                                    1;
}

/// Number of phases a timestep runs.
constexpr int64_t num_phases(RecurrentMode m, bool lbr) noexcept
{
    return (m == RecurrentMode::Gru && !lbr) ? 2 : 1;
}

/// The phase kind at @p phase (0 .. num_phases - 1).
constexpr PhaseKind phase_kind(RecurrentMode m, bool lbr, int64_t phase) noexcept
{
    return m == RecurrentMode::Rnn  ? PhaseKind::Rnn :
           m == RecurrentMode::Lstm ? PhaseKind::Lstm :
           lbr                      ? PhaseKind::GruAll :
                                      (phase == 0 ? PhaseKind::GruZr : PhaseKind::GruH);
}

/// ONNX gate index of a phase's first row within W, R and B. Multiply by the
/// hidden width H for the phase's column offset inside the [G·H] gate row.
constexpr int64_t phase_gate_offset(RecurrentMode m, bool lbr, int64_t phase) noexcept
{
    return (m == RecurrentMode::Gru && !lbr && phase == 1) ? 2 : 0;
}

/// Index of the GRU hidden (h~) gate within the phase, or -1 when the phase
/// carries no h~ gate. Only the merged GRU phase (GruAll) holds the h gate's
/// bias inside the phase; a GruH pass's h gate is then gate 0.
constexpr int64_t phase_h_gate(PhaseKind kind) noexcept
{
    return kind == PhaseKind::GruZr ? -1 : (kind == PhaseKind::GruAll ? 2 : 0);
}

} // namespace nnops::backend
