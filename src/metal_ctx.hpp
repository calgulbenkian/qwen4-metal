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
//    memory at init and before every weight upload (fails closed).
//  * upload_tensor reads exact tensor bytes with pread (never mmap) and
//    refuses the Engram tensor (per_layer_token_embd.weight) outright: that
//    table is served only by the F_NOCACHE row gatherer in engram.hpp.
//  * Work is encoded into one MTLCommandBuffer + one serial
//    MTLComputeCommandEncoder per batch; end_batch_and_wait fails closed
//    unless the command buffer completed without a GPU error.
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

// A buffer plus a byte offset into it.
struct MetalBinding {
    const MetalBuffer* buf = nullptr;
    uint64_t offset = 0;
    MetalBinding() = default;
    MetalBinding(const MetalBuffer& b, uint64_t off = 0) : buf(&b), offset(off) {}  // NOLINT(google-explicit-constructor)
    MetalBinding(MetalBuffer&&, uint64_t = 0) = delete;  // never bind a temporary
    // Bytes available from offset to the end of the buffer (0 if invalid).
    uint64_t avail() const { return buf && buf->valid() && offset <= buf->bytes() ? buf->bytes() - offset : 0; }
};

struct MetalGrid {
    uint32_t x = 1, y = 1, z = 1;
};

// Host available memory (free + inactive + speculative pages, from
// host_statistics64 / vm_statistics64). False on a probe failure.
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

    // Test seam: replaces the host RAM probe (nullptr restores the default).
    // Must be set before init / upload to take effect.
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
    bool alloc_scratch(uint64_t bytes, const MetalBuffer** out, std::string* err);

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
    // Commits, waits, and checks the command buffer status. Fails closed on
    // a poisoned batch (nothing is committed), a GPU error, or no batch.
    bool end_batch_and_wait(std::string* err);
    // Drops the active batch without committing.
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

private:
    bool check_ram_floor(uint64_t floor, uint64_t extra_bytes, const char* what, std::string* err) const;
    std::shared_ptr<detail::MetalImpl> impl_;
    RamProbe probe_ = nullptr;
};

}  // namespace q4m
