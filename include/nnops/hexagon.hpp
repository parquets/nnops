#pragma once
/// @file hexagon.hpp
/// @brief Host-side helper API for the optional Hexagon DSP backend.
///
/// Available when the library was built with -DNNOPS_BUILD_HEXAGON=ON
/// (NNOPS_HAS_HEXAGON). Opens one FastRPC session to the CDSP, owns a dspqueue
/// for submitting operator requests, and allocates rpcmem shared-memory buffers
/// mapped into the DSP domain.
///
/// Usage:
///   nnops::hexagon::Session session;
///   session.open();                    // detects DSP arch, loads libnnops-htp-vXX.so
///   nnops::hexagon::Buffer a, b, out;
///   a.allocate(session, bytes); ...
///   ComputeContext ctx;
///   ctx.backend = Backend::Hexagon;
///   ctx.hexagon_session = &session;
///   const HexagonBuffer bufs[] = { a.handle(), b.handle(), out.handle() };
///   ctx.hexagon_buffers = bufs;
///   ctx.hexagon_buffers_count = 3;
///   eltwise(attrs, out_view, a_view, b_view, ctx);
///
/// The DSP side is loaded from ADSP_LIBRARY_PATH as libnnops-htp-v<arch>.so.

#if defined(NNOPS_HAS_HEXAGON)

#include "nnops/core/compute_context.hpp"
#include "nnops/core/status.hpp"

#include <cstddef>
#include <cstdint>

namespace nnops::hexagon {

/// One FastRPC session + dspqueue to a Hexagon DSP domain.
/// Not copyable; one Session should not be shared across threads without
/// external locking (submit() is serialized internally per session).
class Session {
public:
    Session();
    ~Session();
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    /// Open the FastRPC session and dspqueue. arch == 0 auto-detects the DSP
    /// version (73 / 75 / 79 / 81 ...); domain defaults to 3 (CDSP).
    Status open(int arch = 0, int domain = 3);
    void close();

    bool is_open() const noexcept;
    int arch() const noexcept;
    int domain() const noexcept;
    const char* last_error() const noexcept;

    /// DSP-reported duration (microseconds) of the last submitted operation.
    uint64_t last_cycles() const noexcept;

    /// Low-level synchronous submit: sends one encoded request over the queue
    /// with the given shared-memory buffers and waits for the DSP response.
    Status submit(const void* req, size_t req_size, const HexagonBuffer* bufs, int n_bufs,
                  void* rsp, size_t rsp_size, uint64_t* cycles = nullptr);

private:
    struct Impl;
    Impl* impl_;
};

/// Shared-memory buffer allocated with rpcmem (128-byte padded) and mapped
/// into the session's DSP domain.
class Buffer {
public:
    Buffer();
    ~Buffer();
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    /// Allocate shared memory and register it with the DSP domain.
    Status allocate(Session& session, size_t bytes);
    void release();

    void* data() noexcept;
    const void* data() const noexcept;
    size_t size() const noexcept;
    int fd() const noexcept;

    /// Descriptor to place in ComputeContext::hexagon_buffers.
    HexagonBuffer handle() const noexcept;

private:
    struct Impl;
    Impl* impl_;
};

}  // namespace nnops::hexagon

#endif  // NNOPS_HAS_HEXAGON
