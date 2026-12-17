/*
 * hexagon_protocol.h -- wire protocol shared by the ARM host backend and the
 * Hexagon DSP skel.
 *
 * Pure C, fixed-width PODs only: the host (C++23) packs one request per
 * operator call and sends it over dspqueue; the DSP reads it in a C skel.
 * Buffer references travel in the dspqueue buffer list (inputs first, output
 * last), and each tensor descriptor names its buffer through buf_index.
 */
#ifndef NNOPS_HEXAGON_PROTOCOL_H
#define NNOPS_HEXAGON_PROTOCOL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NNOPS_HEX_MAGIC    0x4E4E4858u /* 'NNHX' */
#define NNOPS_HEX_VERSION  1u

#define NNOPS_HEX_MAX_RANK    8
#define NNOPS_HEX_MAX_INPUTS  4
#define NNOPS_HEX_MAX_TENSORS (NNOPS_HEX_MAX_INPUTS + 1)
#define NNOPS_HEX_MAX_BUFS    NNOPS_HEX_MAX_TENSORS
#define NNOPS_HEX_MAX_ATTRS   8

enum nnops_hex_status {
    NNOPS_HEX_STATUS_OK               = 0,
    NNOPS_HEX_STATUS_UNSUPPORTED      = 1,
    NNOPS_HEX_STATUS_INVALID_ARGUMENT = 2,
    NNOPS_HEX_STATUS_OUT_OF_MEMORY    = 3,
    NNOPS_HEX_STATUS_INTERNAL         = 4,
};

enum nnops_hex_opcode {
    NNOPS_HEX_OP_INVALID = 0,
    NNOPS_HEX_OP_ELTWISE = 1,
    /* Internal: DSP releases VTCM on its dspqueue thread before teardown. */
    NNOPS_HEX_OP_SHUTDOWN = 0x7fffffffu,
};

/* Mirrors nnops::DataType (values are the wire contract, not the C++ enum). */
enum nnops_hex_dtype {
    NNOPS_HEX_DTYPE_F32     = 0,
    NNOPS_HEX_DTYPE_F16     = 1,
    NNOPS_HEX_DTYPE_BF16    = 2,
    NNOPS_HEX_DTYPE_S8      = 3,
    NNOPS_HEX_DTYPE_U8      = 4,
    NNOPS_HEX_DTYPE_S32     = 5,
    NNOPS_HEX_DTYPE_S64     = 6,
    NNOPS_HEX_DTYPE_F8_E4M3 = 7,
    NNOPS_HEX_DTYPE_F8_E5M2 = 8,
    NNOPS_HEX_DTYPE_S4      = 9,
    NNOPS_HEX_DTYPE_U4      = 10,
    NNOPS_HEX_DTYPE_Q4_1    = 11,
    NNOPS_HEX_DTYPE_Q4_0    = 12,
    NNOPS_HEX_DTYPE_Q8_0    = 13,
};

enum nnops_hex_layout {
    NNOPS_HEX_LAYOUT_DENSE  = 0,
    NNOPS_HEX_LAYOUT_NHWC   = 1,
    NNOPS_HEX_LAYOUT_NDHWC  = 2,
};

enum nnops_hex_eltwise_type {
    NNOPS_HEX_ELTWISE_ADD = 0,
    NNOPS_HEX_ELTWISE_SUB = 1,
    NNOPS_HEX_ELTWISE_MUL = 2,
    NNOPS_HEX_ELTWISE_DIV = 3,
    NNOPS_HEX_ELTWISE_MIN = 4,
    NNOPS_HEX_ELTWISE_MAX = 5,
    NNOPS_HEX_ELTWISE_POW = 6,
};

/* Bit flags in nnops_hex_req::flags. */
#define NNOPS_HEX_REQ_F_ADD_TO     (1u << 0)
#define NNOPS_HEX_REQ_F_A_SCALAR   (1u << 1)
#define NNOPS_HEX_REQ_F_B_SCALAR   (1u << 2)
#define NNOPS_HEX_REQ_F_ROWS_FLAT  (1u << 3)

struct nnops_hex_tensor {
    uint32_t dtype;
    uint32_t layout;
    uint32_t rank;
    uint32_t buf_index;   /* index into the dspqueue buffer list */
    int64_t  dims[NNOPS_HEX_MAX_RANK];
    int64_t  pitch_bytes; /* bytes between rows (for rank >= 2) */
    int64_t  numel;
};

struct nnops_hex_req {
    uint32_t magic;
    uint32_t version;
    uint32_t opcode;
    uint32_t flags;
    uint32_t n_inputs;
    uint32_t n_tensors;
    uint32_t n_bufs;
    uint32_t reserved0;
    int32_t  attrs[NNOPS_HEX_MAX_ATTRS];
    struct nnops_hex_tensor tensors[NNOPS_HEX_MAX_TENSORS];
};

struct nnops_hex_rsp {
    uint32_t magic;
    uint32_t opcode;
    int32_t  status;
    uint32_t reserved;
    uint64_t cycles;
};

#ifdef __cplusplus
}
#endif

#endif /* NNOPS_HEXAGON_PROTOCOL_H */
