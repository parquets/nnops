#pragma once
/// @file data_type.hpp
/// @brief DataType enum and compile-time traits for the nnops library.
///
/// q4_0, q4_1 and q8_0 are llama.cpp block formats covering 32 values per block.
/// q4_0/q4_1 share 16 nibble bytes (value j in the low nibble of byte j, value
/// j + 16 in the high); q8_0 stores 32 signed bytes.
/// q4_0 is 18 bytes (fp16 d only) and decodes to d·(q − 8); q4_1 is 20 bytes
/// (fp16 d and m) and decodes to d·q + m; q8_0 is 34 bytes (fp16 d, 32 int8)
/// and decodes to d·q. None has a per-element storage
/// unit, so data_type_size() returns 0 — like the 4-bit types — and every
/// row/stride computation must go through data_type_row_bytes() /
/// data_type_stride_unit() rather than multiplying by the element size. All are
/// self-describing, so QuantParams is not used for them; decode with pack_q4()
/// in <nnops/detail/q4.hpp> (vectorized pack kernels in
/// src/backend/cpu/x86_64/pack_q4.hpp and aarch64/pack_q4.hpp).
///
/// is_quantized_dtype() covers s8/u8/s4/u4 only: fp8 (f8_e4m3/f8_e5m2) are float
/// formats with no integer zero_point, and the block formats carry their own
/// per-block scale (and offset).

#include <cstdint>
#include <cstddef>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define NNOPS_DATA_TYPE_HD __host__ __device__
#else
#define NNOPS_DATA_TYPE_HD
#endif

namespace nnops {

/// Supported data types for tensor elements.
enum class DataType : uint8_t {
    f32  = 0,  ///< 32-bit IEEE float
    f16  = 1,  ///< 16-bit IEEE half-precision (stored as uint16_t)
    bf16 = 2,  ///< bfloat16 (stored as uint16_t)
    s8      = 3,  ///< signed 8-bit integer
    u8      = 4,  ///< unsigned 8-bit integer
    s32     = 5,  ///< signed 32-bit integer
    s64     = 6,  ///< signed 64-bit integer
    f8_e4m3 = 7,  ///< 8-bit float E4M3 (4 exponent, 3 mantissa) — precision
    f8_e5m2 = 8,  ///< 8-bit float E5M2 (5 exponent, 2 mantissa) — range
    s4      = 9,  ///< signed 4-bit integer (2 values packed per byte, low nibble first)
    u4      = 10, ///< unsigned 4-bit integer (2 values packed per byte, low nibble first)
    q4_1    = 11, ///< llama.cpp Q4_1 block format (see file header)
    q4_0    = 12, ///< llama.cpp Q4_0 block format (see file header)
    q8_0    = 13, ///< llama.cpp Q8_0 block format (see file header)
};

/// Runtime metadata for one DataType — the single table behind size/bits,
/// block geometry, and block layout offsets. Add a datatype by extending this
/// switch and the enum above; callers never spell out per-format offsets or
/// byte counts themselves.
struct DataTypeInfo {
    const char* name;
    size_t size;          ///< bytes per element; 0 for sub-byte / block-packed
    int bits;             ///< bits per logical value
    bool block_packed;
    int64_t block_elems;  ///< values per block (block-packed only)
    size_t block_bytes;   ///< bytes per block (block-packed only)
    bool has_min;         ///< Q4_1-style per-block fp16 min after scale
    size_t scale_offset;  ///< fp16 scale offset inside a block
    size_t min_offset;    ///< fp16 min offset inside a block (has_min)
    size_t quant_offset;  ///< packed quants offset inside a block
    bool signed_quants;   ///< q8_0 int8 quants; false for unsigned nibbles
    bool quantized_zp;    ///< s8/u8/s4/u4 scale+zero-point quantization
};

NNOPS_DATA_TYPE_HD constexpr DataTypeInfo data_type_info(DataType dt) noexcept
{
    switch (dt) {
    case DataType::f32:
        return {"f32", 4, 32, false, 0, 0, false, 0, 0, 0, false, false};
    case DataType::f16:
        return {"f16", 2, 16, false, 0, 0, false, 0, 0, 0, false, false};
    case DataType::bf16:
        return {"bf16", 2, 16, false, 0, 0, false, 0, 0, 0, false, false};
    case DataType::s8:
        return {"s8", 1, 8, false, 0, 0, false, 0, 0, 0, false, true};
    case DataType::u8:
        return {"u8", 1, 8, false, 0, 0, false, 0, 0, 0, false, true};
    case DataType::s32:
        return {"s32", 4, 32, false, 0, 0, false, 0, 0, 0, false, false};
    case DataType::s64:
        return {"s64", 8, 64, false, 0, 0, false, 0, 0, 0, false, false};
    case DataType::f8_e4m3:
        return {"f8_e4m3", 1, 8, false, 0, 0, false, 0, 0, 0, false, false};
    case DataType::f8_e5m2:
        return {"f8_e5m2", 1, 8, false, 0, 0, false, 0, 0, 0, false, false};
    case DataType::s4:
        return {"s4", 0, 4, false, 0, 0, false, 0, 0, 0, false, true};
    case DataType::u4:
        return {"u4", 0, 4, false, 0, 0, false, 0, 0, 0, false, true};
    case DataType::q4_1:
        // fp16 d, fp16 m, 16 nibble bytes.
        return {"q4_1", 0, 4, true, 32, 20, true, 0, 2, 4, false, false};
    case DataType::q4_0:
        // fp16 d, 16 nibble bytes.
        return {"q4_0", 0, 4, true, 32, 18, false, 0, 0, 2, false, false};
    case DataType::q8_0:
        // fp16 d, 32 signed bytes.
        return {"q8_0", 0, 8, true, 32, 34, false, 0, 0, 2, true, false};
    }
    return {"unknown", 0, 0, false, 0, 0, false, 0, 0, 0, false, false};
}

/// Human-readable name of @p dt ("f32", "q4_0", ...); "unknown" if invalid.
constexpr const char* data_type_name(DataType dt) noexcept {
    return data_type_info(dt).name;
}

/// Compile-time traits for each DataType.
template <DataType D>
struct DataTypeTraits;

template <>
struct DataTypeTraits<DataType::f32> {
    using ctype = float;
    static constexpr size_t size = data_type_info(DataType::f32).size;
    static constexpr const char* name = data_type_info(DataType::f32).name;
};

template <>
struct DataTypeTraits<DataType::f16> {
    using ctype = uint16_t;
    static constexpr size_t size = data_type_info(DataType::f16).size;
    static constexpr const char* name = data_type_info(DataType::f16).name;
};

template <>
struct DataTypeTraits<DataType::bf16> {
    using ctype = uint16_t;
    static constexpr size_t size = data_type_info(DataType::bf16).size;
    static constexpr const char* name = data_type_info(DataType::bf16).name;
};

template <>
struct DataTypeTraits<DataType::s8> {
    using ctype = int8_t;
    static constexpr size_t size = data_type_info(DataType::s8).size;
    static constexpr const char* name = data_type_info(DataType::s8).name;
};

template <>
struct DataTypeTraits<DataType::u8> {
    using ctype = uint8_t;
    static constexpr size_t size = data_type_info(DataType::u8).size;
    static constexpr const char* name = data_type_info(DataType::u8).name;
};

template <>
struct DataTypeTraits<DataType::s32> {
    using ctype = int32_t;
    static constexpr size_t size = data_type_info(DataType::s32).size;
    static constexpr const char* name = data_type_info(DataType::s32).name;
};

template <>
struct DataTypeTraits<DataType::s64> {
    using ctype = int64_t;
    static constexpr size_t size = data_type_info(DataType::s64).size;
    static constexpr const char* name = data_type_info(DataType::s64).name;
};

template <>
struct DataTypeTraits<DataType::f8_e4m3> {
    using ctype = uint8_t;
    static constexpr size_t size = data_type_info(DataType::f8_e4m3).size;
    static constexpr const char* name = data_type_info(DataType::f8_e4m3).name;
};

template <>
struct DataTypeTraits<DataType::f8_e5m2> {
    using ctype = uint8_t;
    static constexpr size_t size = data_type_info(DataType::f8_e5m2).size;
    static constexpr const char* name = data_type_info(DataType::f8_e5m2).name;
};

template <>
struct DataTypeTraits<DataType::s4> {
    using ctype = uint8_t;   ///< packed byte storage; 2 int4 values per byte (low nibble first)
    static constexpr size_t size = data_type_info(DataType::s4).size;
    static constexpr const char* name = data_type_info(DataType::s4).name;
};

template <>
struct DataTypeTraits<DataType::u4> {
    using ctype = uint8_t;   ///< packed byte storage; 2 uint4 values per byte (low nibble first)
    static constexpr size_t size = data_type_info(DataType::u4).size;
    static constexpr const char* name = data_type_info(DataType::u4).name;
};

template <>
struct DataTypeTraits<DataType::q4_1> {
    using ctype = uint8_t;   ///< block storage; 32 values per 20-byte block
    static constexpr size_t size = data_type_info(DataType::q4_1).size;
    static constexpr const char* name = data_type_info(DataType::q4_1).name;
};

template <>
struct DataTypeTraits<DataType::q4_0> {
    using ctype = uint8_t;   ///< block storage; 32 values per 18-byte block
    static constexpr size_t size = data_type_info(DataType::q4_0).size;
    static constexpr const char* name = data_type_info(DataType::q4_0).name;
};

template <>
struct DataTypeTraits<DataType::q8_0> {
    using ctype = uint8_t;   ///< block storage; 32 values per 34-byte block
    static constexpr size_t size = data_type_info(DataType::q8_0).size;
    static constexpr const char* name = data_type_info(DataType::q8_0).name;
};

// ---- Block-packed formats ----
// No per-element storage unit: use data_type_row_bytes()/stride_unit(), not size.

/// Block layout metadata for a block-packed dtype; valid=false for others.
struct BlockFormatTraits {
    bool valid = false;
    int64_t block_elems = 0;
    size_t block_bytes = 0;
    bool has_min = false;
    size_t scale_offset = 0;
    size_t min_offset = 0;
    size_t quant_offset = 0;
    bool signed_quants = false;
};

NNOPS_DATA_TYPE_HD constexpr BlockFormatTraits block_format_traits(DataType dt) noexcept
{
    const DataTypeInfo info = data_type_info(dt);
    return {info.block_packed, info.block_elems, info.block_bytes, info.has_min,
            info.scale_offset, info.min_offset, info.quant_offset, info.signed_quants};
}

/// Elements covered by one Q4_0/Q4_1/Q8_0 block.
inline constexpr int64_t q4_block_elems = data_type_info(DataType::q4_0).block_elems;

/// Bytes of one Q4_1 block: fp16 d, fp16 m, 16 nibbles.
inline constexpr size_t q4_1_block_bytes = data_type_info(DataType::q4_1).block_bytes;

/// Bytes of one Q4_0 block: fp16 d, 16 nibbles.
inline constexpr size_t q4_0_block_bytes = data_type_info(DataType::q4_0).block_bytes;

/// Bytes of one Q8_0 block: fp16 d, 32 signed bytes.
inline constexpr size_t q8_0_block_bytes = data_type_info(DataType::q8_0).block_bytes;

/// Back-compat aliases; every block format shares the 32-value block.
inline constexpr int64_t q4_1_block_elems = q4_block_elems;
inline constexpr int64_t q4_0_block_elems = q4_block_elems;
inline constexpr int64_t q8_0_block_elems = q4_block_elems;

/// True for types stored in fixed-size blocks rather than whole bytes per element.
constexpr bool is_block_packed_dtype(DataType dt) noexcept {
    return data_type_info(dt).block_packed;
}

/// True for the Q4 family (Q4_0/Q4_1); false for Q8_0.
constexpr bool is_q4_block_dtype(DataType dt) noexcept {
    return dt == DataType::q4_0 || dt == DataType::q4_1;
}

/// Bytes of one block of a block-packed dtype; 0 for every other type.
constexpr size_t data_type_block_bytes(DataType dt) noexcept {
    return data_type_info(dt).block_bytes;
}

/// Values covered by one block of a block-packed dtype; 0 for every other type.
constexpr int64_t data_type_block_elems(DataType dt) noexcept {
    return data_type_info(dt).block_elems;
}

/// Size in bytes of one element of @p dt.
constexpr size_t data_type_size(DataType dt) noexcept {
    return data_type_info(dt).size;
}

/// Storage unit of one row step: element size, or block size for block-packed
/// (q4_0 → 18, q4_1 → 20, q8_0 → 34 bytes); 0 for nibble types, which have no
/// single-unit storage.
constexpr size_t data_type_stride_unit(DataType dt) noexcept {
    const size_t bb = data_type_block_bytes(dt);
    return bb != 0 ? bb : data_type_size(dt);
}

/// Bytes in one row of @p cols elements; sub-byte and block-packed round up.
constexpr size_t data_type_row_bytes(DataType dt, int64_t cols) noexcept {
    if (cols <= 0) {
        return 0;
    }
    if (const size_t bb = data_type_block_bytes(dt); bb != 0) {
        const int64_t be = data_type_block_elems(dt);
        return static_cast<size_t>((cols + be - 1) / be) * bb;
    }
    if (dt == DataType::s4 || dt == DataType::u4) {
        return static_cast<size_t>((cols + 1) / 2);
    }
    return static_cast<size_t>(cols) * data_type_size(dt);
}

/// True for integer quantized storage that uses scale/zero_point dequantization
/// (s8, u8, s4, u4).
constexpr bool is_quantized_dtype(DataType dt) noexcept {
    return data_type_info(dt).quantized_zp;
}

/// Bit width of one element; essential for packed types (s4/u4 → 4). 0 if unknown.
constexpr int data_type_bits(DataType dt) noexcept {
    return data_type_info(dt).bits;
}

}  // namespace nnops

#undef NNOPS_DATA_TYPE_HD
