// Objective-C++ Metal runtime behind a pure C++ interface.
//
// Contract: specs/SLICE-2-METAL-CORE.md §1 and ARCHITECTURE.md §1.
//  * Shaders are compiled at runtime from q4m::metal_shader_source() via
//    -[MTLDevice newLibraryWithSource:options:error:]; one cached compute
//    pipeline per kernel name, built at init (fails closed on any compile
//    error or missing kernel).
//  * GPU memory is MTLResourceStorageModeShared, tracked per context and
//    capped by max_gpu_bytes (0 = uncapped).
//  * min_free_ram_bytes (Studio guardrail) is checked against host available
//    memory at init and before each new Metal buffer allocation.
//  * upload_tensor reads exact tensor bytes with pread (never mmap) and
//    refuses the Engram tensor (per_layer_token_embd.weight) outright: that
//    table is served only by the F_NOCACHE row gatherer in engram.hpp.
//  * Work is encoded into one MTLCommandBuffer + one serial
//    MTLComputeCommandEncoder per batch; end_batch_and_wait fails closed
//    unless the command buffer completed without a GPU error.
//  * Scratch arena (specs/SLICE-5-PERF-PROFILES.md §2): one persistent
//    shared buffer, reserved once and charged like any allocation, from which
//    alloc_arena_scratch bump-allocates 256-byte aligned batch temporaries
//    with no newBufferWithLength and no memset. The cursor restarts at 0 on
//    every begin_batch; arena_mark / arena_rewind recycle it between serially
//    dependent ops inside one batch (the serial encoder runs every dispatch
//    after the previous one completed, so a rewound region is only reused by
//    later dispatches). When the arena is absent or exhausted the request
//    falls back to a non-zeroed alloc_scratch buffer (correctness never
//    depends on the arena size).
//
// This header contains no Objective-C and compiles from plain C++.
#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>

#include "engram.hpp"
#include "gguf.hpp"

namespace q4m {

namespace detail {
struct MetalImpl;
}

class MetalContext;

// RAII handle to one shared-storage MTLBuffer. Move-only; the bytes it holds
// are charged to its context until release() or destruction.
class MetalBuffer {
public:
    MetalBuffer() = default;
    ~MetalBuffer();
    MetalBuffer(MetalBuffer&& o) noexcept;
    MetalBuffer& operator=(MetalBuffer&& o) noexcept;
    MetalBuffer(const MetalBuffer&) = delete;
    MetalBuffer& operator=(const MetalBuffer&) = delete;

    bool valid() const { return handle_ != nullptr; }
    void* data() const { return contents_; }  // CPU-visible contents (shared storage)
    uint64_t bytes() const { return bytes_; }  // requested length
    uint64_t charged_bytes() const { return charged_; }  // bytes counted against max_gpu_bytes
    void release();

    // Opaque id<MTLBuffer> (bridged, not retained). For metal_ctx.mm only.
    void* native_handle() const { return handle_; }
    const detail::MetalImpl* owner() const { return owner_.get(); }

private:
    friend class MetalContext;
    std::shared_ptr<detail::MetalImpl> owner_;
    void* handle_ = nullptr;    // CFBridgingRetain-ed id<MTLBuffer>
    void* contents_ = nullptr;
    uint64_t bytes_ = 0;
    uint64_t charged_ = 0;
};

// A buffer plus a byte offset into it, optionally limited to `length` bytes
// (0 = to the end of the buffer). Arena sub-allocations carry their exact
// length so host-side extent checks stay as strict as for whole buffers.
struct MetalBinding {
    const MetalBuffer* buf = nullptr;
    uint64_t offset = 0;
    uint64_t length = 0;
    MetalBinding() = default;
    MetalBinding(const MetalBuffer& b, uint64_t off = 0, uint64_t len = 0)  // NOLINT(google-explicit-constructor)
        : buf(&b), offset(off), length(len) {}
    MetalBinding(MetalBuffer&&, uint64_t = 0, uint64_t = 0) = delete;  // never bind a temporary
    // Bytes available from offset (0 if invalid): to the end of the buffer,
    // capped at `length` when set.
    uint64_t avail() const {
        if (!buf || !buf->valid() || offset > buf->bytes()) return 0;
        const uint64_t rem = buf->bytes() - offset;
        return (length != 0 && length < rem) ? length : rem;
    }
    // The view `off` bytes further in, keeping the length cap (a view at or
    // past avail() is empty: avail() == 0; overflow-safe for any off).
    MetalBinding at(uint64_t off) const {
        MetalBinding b = *this;
        const uint64_t av = avail();
        if (off >= av) {
            b.offset = buf && buf->valid() ? buf->bytes() : offset;
            b.length = 0;
        } else {
            b.offset = offset + off;  // off < av <= buf->bytes() - offset
            if (length != 0) b.length = length - off;
        }
        return b;
    }
};

struct MetalGrid {
    uint32_t x = 1, y = 1, z = 1;
};

struct HostRamInfo {
    uint64_t physical_bytes = 0;
    uint64_t free_unused_bytes = 0;
    uint64_t speculative_bytes = 0;  // included in XNU free_count
    uint64_t inactive_bytes = 0;
    uint64_t purgeable_bytes = 0;    // diagnostic only, overlaps other queues
    uint64_t available_bytes = 0;    // free_count + inactive_count, capped at physical RAM
};
bool host_ram_info(HostRamInfo* out, std::string* err);
bool host_available_ram_bytes(uint64_t* out, std::string* err);

// Maps a final MTLCommandBufferStatus (as an integer) plus the GPU error text
// to success: only MTLCommandBufferStatusCompleted (4) passes.
bool metal_command_status_ok(int64_t status, const std::string& gpu_error, std::string* err);

// One context drives one device and at most one active batch; it is not
// meant to be shared across threads without external synchronization.
class MetalContext {
public:
    using RamProbe = bool (*)(uint64_t* avail, std::string* err);

    MetalContext();
    ~MetalContext();
    MetalContext(const MetalContext&) = delete;
    MetalContext& operator=(const MetalContext&) = delete;

    // True when MTLCreateSystemDefaultDevice() returns a device.
    static bool device_available();

    // See the file comment. max_gpu_bytes == 0 disables the cap;
    // min_free_ram_bytes == 0 disables the host RAM floor.
    bool init(std::string* err, uint64_t max_gpu_bytes = 0, uint64_t min_free_ram_bytes = 0);
    bool initialized() const;
    std::string device_name() const;

    bool check_host_ram_floor(uint64_t extra_bytes, const char* what, std::string* err) const;
    // Test seam: replaces the host RAM probe (nullptr restores the default).
    void set_ram_probe(RamProbe probe);

    uint64_t max_gpu_bytes() const;
    uint64_t min_free_ram_bytes() const;
    uint64_t allocated_bytes() const;  // bytes currently charged (all live buffers)

    bool has_kernel(const std::string& name) const;
    // maxTotalThreadsPerThreadgroup of a cached pipeline (0 if unknown).
    uint32_t kernel_max_threads(const std::string& name) const;

    // Allocates a zero-filled shared buffer of `bytes` (> 0), charged against
    // max_gpu_bytes. Any previous contents of *out are released first.
    bool alloc(uint64_t bytes, MetalBuffer* out, std::string* err);
    // alloc + memcpy from host memory.
    bool upload(const void* src, uint64_t bytes, MetalBuffer* out, std::string* err);
    // Batch-scoped scratch buffer (charged like alloc), released when the
    // batch ends. Requires an active batch; *out stays valid until then.
    // zero == false skips the CPU zero-fill (only for buffers every reader
    // sees fully written by an earlier dispatch).
    bool alloc_scratch(uint64_t bytes, const MetalBuffer** out, std::string* err, bool zero = true);

    // Serial dispatches may reuse the same fully overwritten buffer within a batch.
    bool alloc_reusable_batch_scratch(uint32_t slot, uint64_t bytes, const MetalBuffer** out, std::string* err);

    // Persistent scratch arena (see the file comment). reserve replaces any
    // previous arena (refused inside a batch); the buffer is charged against
    // max_gpu_bytes and counted in allocated_bytes() until release.
    bool reserve_scratch_arena(uint64_t bytes, std::string* err);
    void release_scratch_arena();
    uint64_t scratch_arena_bytes() const;  // reserved capacity (0 = none)
    uint64_t arena_mark() const;           // current bump cursor
    // Resets the cursor to an earlier mark (marks past the cursor are ignored).
    void arena_rewind(uint64_t mark);
    // 256-byte aligned, non-zeroed sub-allocation of `bytes` (> 0) bound as
    // {arena, offset, bytes}. Requires an active batch. Falls back to a
    // non-zeroed alloc_scratch buffer when the arena is absent or exhausted.
    bool alloc_arena_scratch(uint64_t bytes, MetalBinding* out, std::string* err);
    // Requests served by the fallback since init (diagnostics / tests).
    uint64_t arena_fallbacks() const;
    // Batch-scoped arena override for large prefill chunks (T > persistent
    // arena): allocates one 256-byte-aligned non-zeroed batch buffer (charged
    // against max_gpu_bytes and released when the batch ends) and directs
    // alloc_arena_scratch / arena_mark / arena_rewind into it for this batch,
    // so per-layer temporaries are recycled instead of accumulating across all
    // layers. Must be called inside an active batch before any arena
    // allocations in that batch.
    bool use_batch_arena(uint64_t bytes, std::string* err);
    // Number of batches that activated a batch-scoped arena (diagnostics / tests).
    uint64_t batch_arena_uses() const;

    // Uploads one GGUF tensor's exact bytes (nbytes at abs_offset of its
    // shard) through pread. Refuses kEngramTensorName and any tensor whose
    // byte range overlaps it; checks min_free_ram_bytes (available memory
    // must stay >= floor + nbytes) and max_gpu_bytes before reading.
    bool upload_tensor(const GGUFModel& model, const std::string& name, MetalBuffer* out, std::string* err,
                       const EngramIo& io = default_engram_io());

    // Batched encoding.
    bool begin_batch(std::string* err);
    bool in_batch() const;
    // Encodes one dispatch of `kernel` into the active batch: buffers are
    // bound at indices 0..n-1, `params` (if non-null, <= 4 KiB) at index n.
    // On any validation failure the batch is poisoned and false is returned.
    bool encode(const std::string& kernel, std::initializer_list<MetalBinding> buffers, const void* params,
                size_t params_bytes, MetalGrid threadgroups, MetalGrid threads_per_threadgroup, std::string* err);
    // Slice 9 (specs/SLICE-9-PLE-ROOFLINE.md §3.4.5): ends the current
    // encoder, commits the current command buffer asynchronously onto the
    // same serial queue (so the GPU starts on it while the host keeps
    // working), and opens a fresh command buffer + serial encoder for the
    // rest of the batch. The batch scratch, the scratch arena cursor and any
    // batch-scoped arena are kept. Every committed prefix is tracked:
    // end_batch_and_wait waits for and checks all of them, abort_batch waits
    // for them before releasing scratch. Fails (nothing committed) on a
    // poisoned batch or outside a batch.
    bool commit_and_continue_batch(std::string* err);
    // Command buffers committed by commit_and_continue_batch in the active
    // batch (0 outside a batch; diagnostics / tests).
    uint64_t batch_commits() const;
    // Commits, waits, and checks the command buffer status. Fails closed on
    // a poisoned batch (nothing more is committed), a GPU error in any of the
    // batch's command buffers, or no batch.
    bool end_batch_and_wait(std::string* err);
    // Drops the active batch without committing (waiting for any prefix
    // already committed by commit_and_continue_batch).
    void abort_batch();
    // Marks the active batch failed (ops call this on host-side validation
    // errors) so end_batch_and_wait refuses to commit it. No-op outside a batch.
    void poison_batch(const std::string& msg);

    // Convenience for tests and one-off work: begin + fn + end_batch_and_wait.
    template <typename Fn>
    bool run_batch(Fn&& fn, std::string* err) {
        if (!begin_batch(err)) return false;
        if (!fn()) {
            if (in_batch()) abort_batch();
            return false;
        }
        return end_batch_and_wait(err);
    }

    // Slice 10: small-batch GEMM hint for speculative verify bursts (2 <= T <= 17).
    // When true, mul_mat routes MmSg (32x32 prefill MMA) to Mm (Slice 5 8-token
    // Split-K GEMM), avoiding 9-threadgroup under-occupancy on wide-K narrow-out
    // HC projections (8192 -> 260) and zero-padded 32-column MMA tiles on small T.
    // Default false keeps Slice 9's metal_mat_kernel() policy unchanged.
    bool prefer_small_mm() const { return prefer_small_mm_; }
    void set_prefer_small_mm(bool v) { prefer_small_mm_ = v; }

    static constexpr uint64_t kArenaAlign = 256;

private:
    bool open_command_buffer(std::string* err);  // impl_->cb + impl_->enc for the active batch
    bool check_ram_floor(uint64_t floor, uint64_t extra_bytes, const char* what, std::string* err) const;
    std::shared_ptr<detail::MetalImpl> impl_;
    RamProbe probe_ = nullptr;
    MetalBuffer arena_;            // declared after impl_: released first
    uint64_t arena_fallbacks_ = 0;
    uint64_t batch_arena_uses_ = 0;
    bool prefer_small_mm_ = false;
};

}  // namespace q4m
