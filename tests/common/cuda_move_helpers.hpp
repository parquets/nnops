#pragma once
/// @file cuda_move_helpers.hpp
/// @brief Shared host-tensor builders for the merged CUDA movement / index cases.
#ifdef NNOPS_HAS_CUDA
#include "common/test_helpers.hpp"
#include "common/cuda_test_helper.hpp"
#include <algorithm>
#include <cstddef>
#include <vector>
namespace nnops::test::mv {

inline HostTensor mv_rnd(std::vector<int64_t> shape, DataType dt = DataType::f32,
                         bool padded = false, uint64_t seed = 17)
{
    return make_host_random(shape, dt, padded, seed, -0.5f, 0.5f);
}

inline HostTensor mv_raw(std::vector<int64_t> shape, DataType dt)
{
    HostTensor t;
    const TensorView probe(shape, dt, nullptr);
    t.bytes.resize(probe.storage_bytes());
    for (size_t i = 0; i < t.bytes.size(); ++i) {
        t.bytes[i] = std::byte(static_cast<unsigned char>(i * 37u + 11u));
    }
    t.view = TensorView(shape, dt, t.bytes.data());
    return t;
}

inline HostTensor mv_idxs(std::vector<int64_t> shape, DataType dt,
                          std::vector<int64_t> values)
{
    HostTensor t;
    const TensorView probe(shape, dt, nullptr);
    t.bytes.assign(probe.storage_bytes(), std::byte{0});
    const size_t n = std::min(values.size(), static_cast<size_t>(probe.numel()));
    if (dt == DataType::s64) {
        auto* p = reinterpret_cast<int64_t*>(t.bytes.data());
        for (size_t i = 0; i < n; ++i) { p[i] = values[i]; }
    } else {
        auto* p = reinterpret_cast<int32_t*>(t.bytes.data());
        for (size_t i = 0; i < n; ++i) { p[i] = static_cast<int32_t>(values[i]); }
    }
    t.view = TensorView(shape, dt, t.bytes.data());
    return t;
}

}  // namespace nnops::test::mv
#endif  // NNOPS_HAS_CUDA
