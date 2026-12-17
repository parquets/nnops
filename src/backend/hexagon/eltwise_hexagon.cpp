/// @file eltwise_hexagon.cpp
/// @brief Hexagon DSP implementation of element-wise binary operations.
///
/// Host side: validate the shared-memory handles, encode one nnops_hex_req
/// (op code, attrs, tensor descriptors) and submit it synchronously over the
/// session's dspqueue. The DSP side runs HVX-vectorized kernels for f32/f16.
///
/// Supported shapes: identical shapes, or one operand with a single element
/// (scalar broadcast). General NumPy broadcasting returns unsupported and the
/// caller can fall back to another backend. Data must be Dense/channel-last
/// with compact rows (no per-row padding).

#include "nnops/ops/eltwise.hpp"
#include "nnops/hexagon.hpp"
#include "hexagon_common.hpp"

#include <cstring>

namespace nnops::backend::hexagon {

namespace {

int wire_eltwise_type(EltwiseType type) noexcept
{
    switch (type) {
    case EltwiseType::Add: return NNOPS_HEX_ELTWISE_ADD;
    case EltwiseType::Sub: return NNOPS_HEX_ELTWISE_SUB;
    case EltwiseType::Mul: return NNOPS_HEX_ELTWISE_MUL;
    case EltwiseType::Div: return NNOPS_HEX_ELTWISE_DIV;
    case EltwiseType::Min: return NNOPS_HEX_ELTWISE_MIN;
    case EltwiseType::Max: return NNOPS_HEX_ELTWISE_MAX;
    case EltwiseType::Pow: return NNOPS_HEX_ELTWISE_POW;
    }
    return -1;
}

/// Number of bytes the view's compact row layout touches.
bool required_bytes(const TensorView& v, uint64_t& out) noexcept
{
    const size_t elem = data_type_size(v.data_type());
    if (elem == 0) {
        return false;
    }
    if (v.rank() <= 1) {
        out = static_cast<uint64_t>(v.numel()) * elem;
        return true;
    }
    const int64_t cols = v.shape(v.rank() - 1);
    int64_t row_elems = cols;
    if (is_channel_last(v.layout()) && v.rank() >= 3) {
        row_elems = v.shape(v.rank() - 2) * cols;
    }
    const int64_t row_bytes = v.pitch();
    int64_t rows = row_elems > 0 ? v.numel() / row_elems : 0;
    out = static_cast<uint64_t>(rows) * static_cast<uint64_t>(row_bytes);
    return true;
}

/// Expected broadcast element count for two shapes; also verifies they are
/// broadcast-compatible (the operator's validate already checked this, but the
/// output descriptor is re-derived here to catch a mismatched output view).
bool broadcast_numel(const TensorView& a, const TensorView& b, int64_t& out) noexcept
{
    const int64_t rank = a.rank() > b.rank() ? a.rank() : b.rank();
    int64_t n = 1;
    for (int64_t i = 0; i < rank; ++i) {
        const int64_t da = (i < rank - a.rank()) ? 1 : a.shape(i - (rank - a.rank()));
        const int64_t db = (i < rank - b.rank()) ? 1 : b.shape(i - (rank - b.rank()));
        if (da != db && da != 1 && db != 1) {
            return false;
        }
        n *= da > db ? da : db;
    }
    out = n;
    return true;
}

}  // namespace

Status eltwise_hexagon(const EltwiseAttributes& attrs, TensorView& output,
                       std::span<const TensorView> inputs, const ComputeContext& ctx)
{
    if (ctx.hexagon_session == nullptr || ctx.hexagon_buffers == nullptr ||
        ctx.hexagon_buffers_count < 3) {
        return Status::invalid_argument;
    }
    if (inputs.size() != 2) {
        return Status::invalid_argument;
    }

    const TensorView& a = inputs[0];
    const TensorView& b = inputs[1];
    const TensorView& out = output;
    const DataType dt = a.data_type();
    if (dt != DataType::f32 && dt != DataType::f16) {
        return Status::unsupported;
    }
    if (b.data_type() != dt || out.data_type() != dt) {
        return Status::invalid_argument;
    }
    if (!flat_compact(a) || !flat_compact(b) || !flat_compact(out)) {
        return Status::unsupported;
    }

    const int64_t n = out.numel();
    int64_t expected = 0;
    if (!broadcast_numel(a, b, expected) || expected != n) {
        return Status::invalid_argument;
    }
    const int64_t an = a.numel();
    const int64_t bn = b.numel();
    if (!(an == n || an == 1) || !(bn == n || bn == 1)) {
        return Status::unsupported;
    }

    if (n == 0) {
        return Status::ok;
    }

    const int op = wire_eltwise_type(attrs.type);
    if (op < 0) {
        return Status::unsupported;
    }
    // pow is scalar-only on the DSP kernel; still supported for correctness.
    nnops_hex_req req{};
    req.magic = NNOPS_HEX_MAGIC;
    req.version = NNOPS_HEX_VERSION;
    req.opcode = NNOPS_HEX_OP_ELTWISE;
    req.n_inputs = 2;
    req.n_tensors = 3;
    req.flags = NNOPS_HEX_REQ_F_ROWS_FLAT;
    if (attrs.add_to) {
        req.flags |= NNOPS_HEX_REQ_F_ADD_TO;
    }
    if (an == 1 && n != 1) {
        req.flags |= NNOPS_HEX_REQ_F_A_SCALAR;
    }
    if (bn == 1 && n != 1) {
        req.flags |= NNOPS_HEX_REQ_F_B_SCALAR;
    }
    req.attrs[0] = op;

    if (!fill_tensor(a, 0, req.tensors[0]) || !fill_tensor(b, 1, req.tensors[1]) ||
        !fill_tensor(out, 2, req.tensors[2])) {
        return Status::unsupported;
    }

    // Deduplicate buffers by fd so an in-place output that aliases an input is
    // referenced once (dspqueue takes one reference per buffer entry).
    HexagonBuffer bufs[NNOPS_HEX_MAX_BUFS];
    int n_bufs = 0;
    const HexagonBuffer* handles = ctx.hexagon_buffers;
    auto add_buffer = [&](const HexagonBuffer& h, uint32_t& index) -> bool {
        if (h.fd < 0) {
            return false;
        }
        for (int i = 0; i < n_bufs; ++i) {
            if (bufs[i].fd == h.fd) {
                index = static_cast<uint32_t>(i);
                return true;
            }
        }
        if (n_bufs >= NNOPS_HEX_MAX_BUFS) {
            return false;
        }
        bufs[n_bufs] = h;
        index = static_cast<uint32_t>(n_bufs);
        ++n_bufs;
        return true;
    };

    uint32_t idx = 0;
    if (!add_buffer(handles[0], idx)) {
        return Status::invalid_argument;
    }
    req.tensors[0].buf_index = idx;
    if (!add_buffer(handles[1], idx)) {
        return Status::invalid_argument;
    }
    req.tensors[1].buf_index = idx;
    if (!add_buffer(handles[2], idx)) {
        return Status::invalid_argument;
    }
    req.tensors[2].buf_index = idx;
    req.n_bufs = static_cast<uint32_t>(n_bufs);

    // A non-accumulating output is write-only for the DSP: skip flushing and
    // invalidating its prior contents on the way in (the response still
    // flushes the DSP's writes back to the host).
    if (!attrs.add_to && req.tensors[2].buf_index != req.tensors[0].buf_index &&
        req.tensors[2].buf_index != req.tensors[1].buf_index) {
        bufs[req.tensors[2].buf_index].flags |= HexagonBuffer::kOutputOnly;
    }

    // Sanity-check that each referenced buffer actually holds the tensor.
    const TensorView* views[3] = {&a, &b, &out};
    const TensorView* unique_views[NNOPS_HEX_MAX_BUFS] = {};
    for (int i = 0; i < 3; ++i) {
        unique_views[req.tensors[i].buf_index] = views[i];
    }
    for (int i = 0; i < n_bufs; ++i) {
        uint64_t need = 0;
        if (unique_views[i] == nullptr || !required_bytes(*unique_views[i], need)) {
            return Status::invalid_argument;
        }
        if (need > 0xffffffffull) {
            return Status::unsupported;
        }
        if (bufs[i].size != 0 && bufs[i].size < need) {
            return Status::invalid_argument;
        }
    }

    nnops_hex_rsp rsp{};
    auto* session = static_cast<::nnops::hexagon::Session*>(ctx.hexagon_session);
    Status st = session->submit(&req, sizeof(req), bufs, n_bufs, &rsp, sizeof(rsp));
    if (is_error(st)) {
        return st;
    }
    if (rsp.magic != NNOPS_HEX_MAGIC || rsp.opcode != NNOPS_HEX_OP_ELTWISE) {
        return Status::internal;
    }
    return map_hex_status(rsp.status);
}

}  // namespace nnops::backend::hexagon
