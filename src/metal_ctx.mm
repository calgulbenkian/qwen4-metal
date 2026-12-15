// Objective-C++ Metal runtime (see metal_ctx.hpp for the contract).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_ctx.hpp"

#include <mach/mach.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "metal_shaders.hpp"

namespace q4m {

namespace {

void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

std::string u64s(uint64_t v) { return std::to_string(v); }

std::string ns_err(NSError* e) {
    if (!e) return "unknown error";
    const char* s = [[e localizedDescription] UTF8String];
    return s ? std::string(s) : std::string("unknown error");
}

// One pread_exact call never asks for more than this (pread rejects
// nbyte > INT_MAX on macOS).
constexpr uint64_t kUploadChunk = 64ull << 20;
constexpr size_t kMaxParamBytes = 4096;
constexpr size_t kMaxBufferArgs = 30;

bool default_ram_probe(uint64_t* avail, std::string* err) { return host_available_ram_bytes(avail, err); }

}  // namespace

namespace detail {

struct MetalImpl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;

    uint64_t max_gpu_bytes = 0;
    uint64_t min_free_ram_bytes = 0;

    mutable std::mutex mu;
    uint64_t allocated = 0;

    // Active batch.
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    bool in_batch = false;
    bool poisoned = false;
    std::string poison_msg;
    std::vector<std::unique_ptr<MetalBuffer>> scratch;
    const MetalBuffer* batch_arena = nullptr;  // non-owning view into scratch; cleared by drop_batch()
    // Command buffers of the active batch already committed by
    // commit_and_continue_batch (in commit order). end_batch_and_wait /
    // abort_batch wait for every one before the batch scratch is released.
    std::vector<id<MTLCommandBuffer>> pending;

    // Waits for every committed prefix command buffer; returns the first
    // failure (status / GPU error) in commit order.
    bool wait_pending(std::string* err) {
        bool ok = true;
        for (id<MTLCommandBuffer> pcb : pending) {
            [pcb waitUntilCompleted];
            std::string e;
            if (!metal_command_status_ok(static_cast<int64_t>(pcb.status), pcb.error ? ns_err(pcb.error) : std::string(),
                                         &e) &&
                ok) {
                ok = false;
                set_err(err, e);
            }
        }
        return ok;
    }

    bool charge(uint64_t n, std::string* err) {
        std::lock_guard<std::mutex> lk(mu);
        uint64_t next = 0;
        if (!checked_add_u64(allocated, n, &next)) {
            set_err(err, "metal: GPU byte accounting overflow");
            return false;
        }
        if (max_gpu_bytes != 0 && next > max_gpu_bytes) {
            set_err(err, "metal: allocation of " + u64s(n) + " bytes exceeds max_gpu_bytes (" + u64s(allocated) +
                             " allocated, cap " + u64s(max_gpu_bytes) + ")");
            return false;
        }
        allocated = next;
        return true;
    }

    void uncharge(uint64_t n) {
        std::lock_guard<std::mutex> lk(mu);
        allocated = n > allocated ? 0 : allocated - n;
    }

    std::array<const MetalBuffer*, 2> reusable{};
    uint64_t arena_cursor = 0;

    void drop_batch() {
        arena_cursor = 0;
        reusable.fill(nullptr);
        cb = nil;
        enc = nil;
        in_batch = false;
        poisoned = false;
        poison_msg.clear();
        batch_arena = nullptr;
        pending.clear();
        scratch.clear();
    }
};

}  // namespace detail

// ---------------------------------------------------------------------------
// Free helpers
// ---------------------------------------------------------------------------
bool host_ram_info(HostRamInfo* out, std::string* err) {
    if (!out) {
        set_err(err, "host_ram_info: null output");
        return false;
    }
    const mach_port_t host = mach_host_self();
    vm_size_t page = 0;
    vm_statistics64_data_t vs{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    const kern_return_t kp = host_page_size(host, &page);
    const kern_return_t ks = host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vs), &count);
    mach_port_deallocate(mach_task_self(), host);
    if (kp != KERN_SUCCESS || ks != KERN_SUCCESS || page == 0) {
        set_err(err, "host_ram_info: host_statistics64 failed");
        return false;
    }
    HostRamInfo info;
    info.physical_bytes = [NSProcessInfo processInfo].physicalMemory;
    uint64_t pages = 0;
    if (vs.speculative_count > vs.free_count ||
        !checked_mul_u64(vs.free_count - vs.speculative_count, page, &info.free_unused_bytes) ||
        !checked_mul_u64(vs.speculative_count, page, &info.speculative_bytes) ||
        !checked_mul_u64(vs.inactive_count, page, &info.inactive_bytes) ||
        !checked_mul_u64(vs.purgeable_count, page, &info.purgeable_bytes) ||
        !checked_add_u64(vs.free_count, vs.inactive_count, &pages) ||
        !checked_mul_u64(pages, page, &info.available_bytes)) {
        set_err(err, "host_ram_info: inconsistent or overflowing page counts");
        return false;
    }
    if (info.physical_bytes) info.available_bytes = std::min(info.available_bytes, info.physical_bytes);
    *out = info;
    return true;
}

bool host_available_ram_bytes(uint64_t* out, std::string* err) {
    if (!out) {
        set_err(err, "host_available_ram_bytes: null output");
        return false;
    }
    HostRamInfo info;
    if (!host_ram_info(&info, err)) return false;
    *out = info.available_bytes;
    return true;
}

bool metal_command_status_ok(int64_t status, const std::string& gpu_error, std::string* err) {
    static_assert(MTLCommandBufferStatusCompleted == 4 && MTLCommandBufferStatusError == 5);
    if (status == static_cast<int64_t>(MTLCommandBufferStatusCompleted)) return true;
    const char* name = "unknown";
    switch (status) {
        case MTLCommandBufferStatusNotEnqueued: name = "not enqueued"; break;
        case MTLCommandBufferStatusEnqueued: name = "enqueued"; break;
        case MTLCommandBufferStatusCommitted: name = "committed"; break;
        case MTLCommandBufferStatusScheduled: name = "scheduled"; break;
        case MTLCommandBufferStatusError: name = "error"; break;
        default: break;
    }
    set_err(err, std::string("metal: command buffer did not complete (status ") + std::to_string(status) + " " + name +
                     ")" + (gpu_error.empty() ? std::string() : ": " + gpu_error));
    return false;
}

// ---------------------------------------------------------------------------
// MetalBuffer
// ---------------------------------------------------------------------------
MetalBuffer::~MetalBuffer() { release(); }

MetalBuffer::MetalBuffer(MetalBuffer&& o) noexcept
    : owner_(std::move(o.owner_)), handle_(o.handle_), contents_(o.contents_), bytes_(o.bytes_), charged_(o.charged_) {
    o.handle_ = nullptr;
    o.contents_ = nullptr;
    o.bytes_ = 0;
    o.charged_ = 0;
}

MetalBuffer& MetalBuffer::operator=(MetalBuffer&& o) noexcept {
    if (this != &o) {
        release();
        owner_ = std::move(o.owner_);
        handle_ = o.handle_;
        contents_ = o.contents_;
        bytes_ = o.bytes_;
        charged_ = o.charged_;
        o.handle_ = nullptr;
        o.contents_ = nullptr;
        o.bytes_ = 0;
        o.charged_ = 0;
    }
    return *this;
}

void MetalBuffer::release() {
    if (handle_) {
        CFRelease(handle_);  // balances CFBridgingRetain in alloc_raw
        if (owner_) owner_->uncharge(charged_);
    }
    handle_ = nullptr;
    contents_ = nullptr;
    bytes_ = 0;
    charged_ = 0;
    owner_.reset();
}

// ---------------------------------------------------------------------------
// MetalContext
// ---------------------------------------------------------------------------
MetalContext::MetalContext() = default;

MetalContext::~MetalContext() {
    if (impl_ && impl_->in_batch) abort_batch();
    release_scratch_arena();
}

bool MetalContext::device_available() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        return dev != nil;
    }
}

bool MetalContext::initialized() const { return impl_ != nullptr; }

std::string MetalContext::device_name() const {
    if (!impl_) return std::string();
    const char* s = [[impl_->device name] UTF8String];
    return s ? std::string(s) : std::string();
}

void MetalContext::set_ram_probe(RamProbe probe) { probe_ = probe; }

uint64_t MetalContext::max_gpu_bytes() const { return impl_ ? impl_->max_gpu_bytes : 0; }
uint64_t MetalContext::min_free_ram_bytes() const { return impl_ ? impl_->min_free_ram_bytes : 0; }

uint64_t MetalContext::allocated_bytes() const {
    if (!impl_) return 0;
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->allocated;
}

bool MetalContext::check_host_ram_floor(uint64_t extra_bytes, const char* what, std::string* err) const {
    return check_ram_floor(min_free_ram_bytes(), extra_bytes, what, err);
}

bool MetalContext::check_ram_floor(uint64_t floor, uint64_t extra_bytes, const char* what, std::string* err) const {
    if (floor == 0) return true;
    uint64_t need = 0;
    if (!checked_add_u64(floor, extra_bytes, &need)) {
        set_err(err, std::string("metal: ") + what + ": min_free_ram_bytes + request overflows");
        return false;
    }
    uint64_t avail = 0;
    std::string perr;
    RamProbe probe = probe_ ? probe_ : default_ram_probe;
    if (!probe(&avail, &perr)) {
        set_err(err, std::string("metal: ") + what + ": cannot read host available memory (" + perr +
                         "); refusing under min_free_ram_bytes");
        return false;
    }
    if (avail < need) {
        set_err(err, std::string("metal: ") + what + ": host available memory " + u64s(avail) +
                         " bytes is below min_free_ram_bytes " + u64s(floor) + " + request " + u64s(extra_bytes) +
                         " bytes; refusing to load");
        return false;
    }
    return true;
}

bool MetalContext::init(std::string* err, uint64_t max_gpu_bytes, uint64_t min_free_ram_bytes) {
    if (impl_) {
        set_err(err, "metal: context already initialized");
        return false;
    }
    @autoreleasepool {
        auto impl = std::make_shared<detail::MetalImpl>();
        impl->device = MTLCreateSystemDefaultDevice();
        if (!impl->device) {
            set_err(err, "metal: MTLCreateSystemDefaultDevice() returned nil (no Metal device)");
            return false;
        }
        impl->max_gpu_bytes = max_gpu_bytes;
        impl->min_free_ram_bytes = min_free_ram_bytes;

        // Host RAM floor before anything is compiled or allocated.
        if (!check_ram_floor(min_free_ram_bytes, 0, "init", err)) return false;

        impl->queue = [impl->device newCommandQueue];
        if (!impl->queue) {
            set_err(err, "metal: newCommandQueue failed");
            return false;
        }

        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        NSString* src = [[NSString alloc] initWithBytes:metal_shader_source().data()
                                                 length:metal_shader_source().size()
                                               encoding:NSUTF8StringEncoding];
        if (!src) {
            set_err(err, "metal: shader source is not valid UTF-8");
            return false;
        }
        NSError* e = nil;
        impl->library = [impl->device newLibraryWithSource:src options:opts error:&e];
        if (!impl->library) {
            set_err(err, "metal: shader compilation failed: " + ns_err(e));
            return false;
        }
        // Slice 2 core inventory + Slice 3 forward-pass kernels + Slice 5
        // decode kernels (the first two lists stay pinned at their Slice 2 /
        // Slice 3 sizes by tests/test_slice2.mm and tests/test_slice3.mm).
        std::vector<std::string> all_names = metal_kernel_names();
        all_names.insert(all_names.end(), metal_forward_kernel_names().begin(), metal_forward_kernel_names().end());
        all_names.insert(all_names.end(), metal_perf_kernel_names().begin(), metal_perf_kernel_names().end());
        // Slice 8 compact KV cache kernels (their own list; the three above stay pinned).
        all_names.insert(all_names.end(), metal_kv_kernel_names().begin(), metal_kv_kernel_names().end());
        // Slice 9 roofline matmul kernels (their own list; the four above stay pinned).
        all_names.insert(all_names.end(), metal_opt_kernel_names().begin(), metal_opt_kernel_names().end());
        // Slice 10 speculative-decoding kernels (their own list; the five above stay pinned).
        all_names.insert(all_names.end(), metal_spec_kernel_names().begin(), metal_spec_kernel_names().end());
        all_names.insert(all_names.end(), metal_s12b_kernel_names().begin(), metal_s12b_kernel_names().end());
        all_names.insert(all_names.end(), metal_s13a_kernel_names().begin(), metal_s13a_kernel_names().end());
        all_names.insert(all_names.end(), metal_s14a_kernel_names().begin(), metal_s14a_kernel_names().end());
        for (const std::string& name : all_names) {
            NSString* nsname = [NSString stringWithUTF8String:name.c_str()];
            id<MTLFunction> fn = [impl->library newFunctionWithName:nsname];
            if (!fn) {
                set_err(err, "metal: kernel '" + name + "' missing from compiled library");
                return false;
            }
            e = nil;
            id<MTLComputePipelineState> pso = [impl->device newComputePipelineStateWithFunction:fn error:&e];
            if (!pso) {
                set_err(err, "metal: pipeline for '" + name + "' failed: " + ns_err(e));
                return false;
            }
            if (pso.threadExecutionWidth != kMetalSimdWidth) {
                set_err(err, "metal: kernel '" + name + "' has SIMD width " + u64s(pso.threadExecutionWidth) +
                                 " (kernels require 32)");
                return false;
            }
            // mul_mv_s8_* launch 256 threads (8 SIMD-groups) per threadgroup.
            if (name.rfind("mul_mv_s8_", 0) == 0 &&
                pso.maxTotalThreadsPerThreadgroup < kMetalS8SimdGroups * kMetalSimdWidth) {
                set_err(err, "metal: kernel '" + name + "' supports only " + u64s(pso.maxTotalThreadsPerThreadgroup) +
                                 " threads per threadgroup (needs 256)");
                return false;
            }
            impl->pipelines.emplace(name, pso);
        }
        impl_ = std::move(impl);
    }
    return true;
}

bool MetalContext::has_kernel(const std::string& name) const {
    return impl_ && impl_->pipelines.count(name) != 0;
}

uint32_t MetalContext::kernel_max_threads(const std::string& name) const {
    if (!impl_) return 0;
    auto it = impl_->pipelines.find(name);
    return it == impl_->pipelines.end() ? 0 : static_cast<uint32_t>(it->second.maxTotalThreadsPerThreadgroup);
}

namespace {

// Allocates without touching *out; the result is charged to impl.
bool alloc_raw(const std::shared_ptr<detail::MetalImpl>& impl, uint64_t bytes, bool zero, std::string* err,
               void** handle, void** contents, uint64_t* charged) {
    if (bytes == 0) {
        set_err(err, "metal: zero-byte allocation");
        return false;
    }
    if (bytes > static_cast<uint64_t>(impl->device.maxBufferLength)) {
        set_err(err, "metal: allocation of " + u64s(bytes) + " bytes exceeds device maxBufferLength " +
                         u64s(static_cast<uint64_t>(impl->device.maxBufferLength)));
        return false;
    }
    if (!impl->charge(bytes, err)) return false;
    @autoreleasepool {
        id<MTLBuffer> b = [impl->device newBufferWithLength:static_cast<NSUInteger>(bytes)
                                                    options:MTLResourceStorageModeShared |
                                                            MTLResourceHazardTrackingModeTracked];
        if (!b) {
            impl->uncharge(bytes);
            set_err(err, "metal: newBufferWithLength(" + u64s(bytes) + ") failed");
            return false;
        }
        uint64_t charge = bytes;
        const uint64_t actual = static_cast<uint64_t>(b.allocatedSize);
        if (actual > bytes) {
            // Charge what the device really reserved.
            if (!impl->charge(actual - bytes, err)) {
                impl->uncharge(bytes);
                return false;
            }
            charge = actual;
        }
        if (zero) std::memset([b contents], 0, static_cast<size_t>(bytes));
        *contents = [b contents];
        *handle = (void*)CFBridgingRetain(b);
        *charged = charge;
    }
    return true;
}

}  // namespace

bool MetalContext::alloc(uint64_t bytes, MetalBuffer* out, std::string* err) {
    if (!out) {
        set_err(err, "metal: alloc: null output");
        return false;
    }
    out->release();
    if (!impl_) {
        set_err(err, "metal: context not initialized");
        return false;
    }
    void* handle = nullptr;
    void* contents = nullptr;
    uint64_t charged = 0;
    if (!check_host_ram_floor(bytes, "alloc", err)) return false;
    if (!alloc_raw(impl_, bytes, true, err, &handle, &contents, &charged)) return false;
    out->owner_ = impl_;
    out->handle_ = handle;
    out->contents_ = contents;
    out->bytes_ = bytes;
    out->charged_ = charged;
    return true;
}

bool MetalContext::upload(const void* src, uint64_t bytes, MetalBuffer* out, std::string* err) {
    if (!src) {
        set_err(err, "metal: upload: null source");
        return false;
    }
    if (!alloc(bytes, out, err)) return false;
    std::memcpy(out->data(), src, static_cast<size_t>(bytes));
    return true;
}

bool MetalContext::alloc_scratch(uint64_t bytes, const MetalBuffer** out, std::string* err, bool zero) {
    if (!out) {
        set_err(err, "metal: alloc_scratch: null output");
        return false;
    }
    *out = nullptr;
    if (!impl_ || !impl_->in_batch) {
        set_err(err, "metal: alloc_scratch requires an active batch");
        return false;
    }
    auto buf = std::make_unique<MetalBuffer>();
    void* handle = nullptr;
    void* contents = nullptr;
    uint64_t charged = 0;
    if (!check_host_ram_floor(bytes, "alloc_scratch", err)) return false;
    if (!alloc_raw(impl_, bytes, zero, err, &handle, &contents, &charged)) return false;
    buf->owner_ = impl_;
    buf->handle_ = handle;
    buf->contents_ = contents;
    buf->bytes_ = bytes;
    buf->charged_ = charged;
    *out = buf.get();
    impl_->scratch.push_back(std::move(buf));
    return true;
}

// ---------------------------------------------------------------------------
// Scratch arena
// ---------------------------------------------------------------------------
bool MetalContext::alloc_reusable_batch_scratch(uint32_t slot, uint64_t bytes, const MetalBuffer** out,
                                                std::string* err) {
    if (!impl_ || !impl_->in_batch || slot >= impl_->reusable.size() || !out || !bytes) {
        set_err(err, "metal: invalid reusable batch scratch request");
        return false;
    }
    // scratch owns every generation until drop_batch, including buffers already bound.
    auto& current = impl_->reusable[slot];
    if (!current || current->bytes() < bytes) {
        const MetalBuffer* next = nullptr;
        if (!alloc_scratch(bytes, &next, err, false)) return false;
        current = next;
    }
    *out = current;
    return true;
}

bool MetalContext::reserve_scratch_arena(uint64_t bytes, std::string* err) {
    if (!impl_) {
        set_err(err, "metal: context not initialized");
        return false;
    }
    if (impl_->in_batch) {
        set_err(err, "metal: reserve_scratch_arena inside a batch");
        return false;
    }
    if (bytes == 0) {
        set_err(err, "metal: reserve_scratch_arena: zero bytes");
        return false;
    }
    uint64_t rounded = 0;
    if (!checked_add_u64(bytes, kArenaAlign - 1, &rounded)) {
        set_err(err, "metal: reserve_scratch_arena: size overflow");
        return false;
    }
    rounded -= rounded % kArenaAlign;
    if (!check_host_ram_floor(rounded, "reserve_scratch_arena", err)) return false;
    release_scratch_arena();
    void* handle = nullptr;
    void* contents = nullptr;
    uint64_t charged = 0;
    if (!alloc_raw(impl_, rounded, false, err, &handle, &contents, &charged)) return false;
    arena_.owner_ = impl_;
    arena_.handle_ = handle;
    arena_.contents_ = contents;
    arena_.bytes_ = rounded;
    arena_.charged_ = charged;
    impl_->arena_cursor = 0;
    return true;
}

void MetalContext::release_scratch_arena() {
    if (!impl_ || impl_->in_batch) return;
    arena_.release();
    impl_->arena_cursor = 0;
}

uint64_t MetalContext::scratch_arena_bytes() const { return arena_.valid() ? arena_.bytes() : 0; }
uint64_t MetalContext::arena_mark() const { return impl_ ? impl_->arena_cursor : 0; }

void MetalContext::arena_rewind(uint64_t mark) {
    if (impl_ && mark <= impl_->arena_cursor) impl_->arena_cursor = mark;
}

uint64_t MetalContext::arena_fallbacks() const { return arena_fallbacks_; }
uint64_t MetalContext::batch_arena_uses() const { return batch_arena_uses_; }

bool MetalContext::use_batch_arena(uint64_t bytes, std::string* err) {
    if (!impl_ || !impl_->in_batch) {
        set_err(err, "metal: use_batch_arena requires an active batch");
        return false;
    }
    if (impl_->batch_arena != nullptr || impl_->arena_cursor != 0) {
        set_err(err, "metal: use_batch_arena must be called before any arena allocations in the batch");
        return false;
    }
    if (bytes == 0) {
        set_err(err, "metal: use_batch_arena: zero bytes");
        return false;
    }
    uint64_t rounded = 0;
    if (!checked_add_u64(bytes, kArenaAlign - 1, &rounded)) {
        set_err(err, "metal: use_batch_arena: size overflow");
        return false;
    }
    rounded -= rounded % kArenaAlign;
    const MetalBuffer* buf = nullptr;
    if (!alloc_scratch(rounded, &buf, err, false)) return false;
    impl_->batch_arena = buf;
    impl_->arena_cursor = 0;
    ++batch_arena_uses_;
    return true;
}

bool MetalContext::alloc_arena_scratch(uint64_t bytes, MetalBinding* out, std::string* err) {
    if (!out) {
        set_err(err, "metal: alloc_arena_scratch: null output");
        return false;
    }
    *out = MetalBinding();
    if (!impl_ || !impl_->in_batch) {
        set_err(err, "metal: alloc_arena_scratch requires an active batch");
        return false;
    }
    if (bytes == 0) {
        set_err(err, "metal: zero-byte allocation");
        return false;
    }
    const MetalBuffer* active = impl_->batch_arena ? impl_->batch_arena : (arena_.valid() ? &arena_ : nullptr);
    if (active && active->valid()) {
        const uint64_t cap = active->bytes();
        const uint64_t start = (impl_->arena_cursor + kArenaAlign - 1) / kArenaAlign * kArenaAlign;  // cursor <= cap
        if (start <= cap && bytes <= cap - start) {
            *out = MetalBinding(*active, start, bytes);
            impl_->arena_cursor = start + bytes;
            return true;
        }
    }
    const MetalBuffer* buf = nullptr;
    if (!alloc_scratch(bytes, &buf, err, false)) return false;
    ++arena_fallbacks_;
    *out = MetalBinding(*buf, 0, bytes);
    return true;
}

bool MetalContext::upload_tensor(const GGUFModel& model, const std::string& name, MetalBuffer* out, std::string* err,
                                 const EngramIo& io) {
    // Zero-RAM Engram invariant: checked before anything else, including
    // initialization, so the refusal can never be bypassed.
    if (name == kEngramTensorName) {
        set_err(err, std::string("metal: upload_tensor refuses '") + kEngramTensorName +
                         "': the Engram table is streamed from NVMe (F_NOCACHE pread rows) and is never resident in "
                         "RAM or GPU memory");
        return false;
    }
    if (!out) {
        set_err(err, "metal: upload_tensor: null output");
        return false;
    }
    out->release();
    if (!impl_) {
        set_err(err, "metal: context not initialized");
        return false;
    }
    const GGUFTensorInfo* ti = model.find_tensor(name);
    if (!ti) {
        set_err(err, "metal: upload_tensor: tensor '" + name + "' not found");
        return false;
    }
    if (const GGUFTensorInfo* eg = model.find_tensor(kEngramTensorName)) {
        uint64_t a_end = 0, b_end = 0;
        const bool ok_a = checked_add_u64(ti->abs_offset, ti->nbytes, &a_end);
        const bool ok_b = checked_add_u64(eg->abs_offset, eg->nbytes, &b_end);
        if (!ok_a || !ok_b ||
            (eg->shard_index == ti->shard_index && ti->abs_offset < b_end && eg->abs_offset < a_end)) {
            set_err(err, "metal: upload_tensor refuses '" + name + "': its bytes overlap the Engram tensor " +
                             kEngramTensorName);
            return false;
        }
    }
    if (ti->nbytes == 0) {
        set_err(err, "metal: upload_tensor: tensor '" + name + "' is empty");
        return false;
    }
    if (!check_ram_floor(impl_->min_free_ram_bytes, ti->nbytes, "upload_tensor", err)) return false;
    if (!io.open_ro || !io.set_nocache || !io.pread_fn || !io.close_fn) {
        set_err(err, "metal: upload_tensor: incomplete I/O table");
        return false;
    }

    void* handle = nullptr;
    void* contents = nullptr;
    uint64_t charged = 0;
    if (!alloc_raw(impl_, ti->nbytes, false, err, &handle, &contents, &charged)) return false;
    MetalBuffer tmp;
    tmp.owner_ = impl_;
    tmp.handle_ = handle;
    tmp.contents_ = contents;
    tmp.bytes_ = ti->nbytes;
    tmp.charged_ = charged;

    const std::string& path = model.shard_path(ti->shard_index);
    const int fd = io.open_ro(path.c_str());
    if (fd < 0) {
        set_err(err, "metal: upload_tensor: cannot open " + path + ": " + std::strerror(errno));
        return false;
    }
    if (io.set_nocache(fd) != 0) {
        io.close_fn(fd);
        set_err(err, "metal: upload_tensor: fcntl(F_NOCACHE) failed on " + path);
        return false;
    }
    auto* dst = static_cast<uint8_t*>(contents);
    for (uint64_t done = 0; done < ti->nbytes;) {
        const uint64_t n = std::min(kUploadChunk, ti->nbytes - done);
        std::string rerr;
        if (!pread_exact(io, fd, dst + done, static_cast<size_t>(n), ti->abs_offset + done, &rerr)) {
            io.close_fn(fd);
            set_err(err, "metal: upload_tensor '" + name + "': " + rerr);
            return false;
        }
        done += n;
    }
    io.close_fn(fd);
    *out = std::move(tmp);
    return true;
}

// ---------------------------------------------------------------------------
// Batches
// ---------------------------------------------------------------------------
bool MetalContext::begin_batch(std::string* err) {
    if (!impl_) {
        set_err(err, "metal: context not initialized");
        return false;
    }
    if (impl_->in_batch) {
        set_err(err, "metal: begin_batch while a batch is already active");
        return false;
    }
    @autoreleasepool {
        if (!open_command_buffer(err)) {
            impl_->drop_batch();
            return false;
        }
    }
    impl_->in_batch = true;
    impl_->poisoned = false;
    impl_->poison_msg.clear();
    impl_->arena_cursor = 0;  // the previous batch has completed or was never committed
    return true;
}

bool MetalContext::open_command_buffer(std::string* err) {
    MTLCommandBufferDescriptor* desc = [MTLCommandBufferDescriptor new];
    desc.retainedReferences = YES;
    desc.errorOptions = MTLCommandBufferErrorOptionEncoderExecutionStatus;
    impl_->cb = [impl_->queue commandBufferWithDescriptor:desc];
    impl_->enc = nil;
    if (!impl_->cb) {
        set_err(err, "metal: commandBufferWithDescriptor failed");
        return false;
    }
    impl_->enc = [impl_->cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
    if (!impl_->enc) {
        set_err(err, "metal: computeCommandEncoder failed");
        return false;
    }
    return true;
}

bool MetalContext::commit_and_continue_batch(std::string* err) {
    if (!impl_ || !impl_->in_batch) {
        set_err(err, "metal: commit_and_continue_batch without an active batch");
        return false;
    }
    if (impl_->poisoned) {
        // Nothing of a poisoned batch reaches the GPU.
        set_err(err, impl_->poison_msg);
        return false;
    }
    @autoreleasepool {
        [impl_->enc endEncoding];
        id<MTLCommandBuffer> cb = impl_->cb;
        [cb commit];  // same serial queue: runs before every later command buffer
        impl_->pending.push_back(cb);
        std::string e;
        if (!open_command_buffer(&e)) {
            poison_batch(e);  // the committed prefix is still waited on by end / abort
            set_err(err, e);
            return false;
        }
    }
    return true;
}

uint64_t MetalContext::batch_commits() const { return impl_ ? impl_->pending.size() : 0; }

bool MetalContext::in_batch() const { return impl_ && impl_->in_batch; }

bool MetalContext::encode(const std::string& kernel, std::initializer_list<MetalBinding> buffers, const void* params,
                          size_t params_bytes, MetalGrid threadgroups, MetalGrid threads_per_threadgroup,
                          std::string* err) {
    if (!impl_ || !impl_->in_batch) {
        set_err(err, "metal: encode('" + kernel + "') outside a batch");
        return false;
    }
    auto poison = [&](const std::string& msg) {
        if (!impl_->poisoned) {
            impl_->poisoned = true;
            impl_->poison_msg = msg;
        }
        set_err(err, msg);
        return false;
    };
    if (impl_->poisoned) return poison(impl_->poison_msg);
    auto it = impl_->pipelines.find(kernel);
    if (it == impl_->pipelines.end()) return poison("metal: unknown kernel '" + kernel + "'");
    id<MTLComputePipelineState> pso = it->second;
    if (buffers.size() > kMaxBufferArgs) return poison("metal: too many buffer arguments for '" + kernel + "'");
    if ((params == nullptr) != (params_bytes == 0) || params_bytes > kMaxParamBytes) {
        return poison("metal: invalid parameter block for '" + kernel + "'");
    }
    size_t idx = 0;
    for (const MetalBinding& b : buffers) {
        if (!b.buf || !b.buf->valid()) return poison("metal: '" + kernel + "' buffer " + u64s(idx) + " is not allocated");
        if (b.buf->owner() != impl_.get()) {
            return poison("metal: '" + kernel + "' buffer " + u64s(idx) + " belongs to another context");
        }
        if (b.offset >= b.buf->bytes() || (b.offset % 4) != 0) {
            return poison("metal: '" + kernel + "' buffer " + u64s(idx) + " offset " + u64s(b.offset) +
                          " is out of range or not 4-byte aligned");
        }
        ++idx;
    }
    const uint64_t tpt = static_cast<uint64_t>(threads_per_threadgroup.x) * threads_per_threadgroup.y *
                         threads_per_threadgroup.z;
    if (tpt == 0 || tpt > static_cast<uint64_t>(pso.maxTotalThreadsPerThreadgroup)) {
        return poison("metal: '" + kernel + "' threadgroup size " + u64s(tpt) + " exceeds pipeline limit " +
                      u64s(static_cast<uint64_t>(pso.maxTotalThreadsPerThreadgroup)));
    }
    if (threadgroups.x == 0 || threadgroups.y == 0 || threadgroups.z == 0) {
        return poison("metal: '" + kernel + "' empty grid");
    }
    id<MTLComputeCommandEncoder> enc = impl_->enc;
    [enc setComputePipelineState:pso];
    idx = 0;
    for (const MetalBinding& b : buffers) {
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf->native_handle();
        [enc setBuffer:mb offset:static_cast<NSUInteger>(b.offset) atIndex:idx];
        ++idx;
    }
    if (params) [enc setBytes:params length:params_bytes atIndex:idx];
    [enc dispatchThreadgroups:MTLSizeMake(threadgroups.x, threadgroups.y, threadgroups.z)
        threadsPerThreadgroup:MTLSizeMake(threads_per_threadgroup.x, threads_per_threadgroup.y,
                                          threads_per_threadgroup.z)];
    return true;
}

void MetalContext::poison_batch(const std::string& msg) {
    if (!impl_ || !impl_->in_batch || impl_->poisoned) return;
    impl_->poisoned = true;
    impl_->poison_msg = msg;
}

void MetalContext::abort_batch() {
    if (!impl_ || !impl_->in_batch) return;
    @autoreleasepool {
        if (impl_->enc) [impl_->enc endEncoding];
        // Command buffers already committed by commit_and_continue_batch may
        // still read the batch scratch: wait for them before releasing it.
        impl_->wait_pending(nullptr);
        impl_->drop_batch();
    }
}

bool MetalContext::end_batch_and_wait(std::string* err) {
    if (!impl_ || !impl_->in_batch) {
        set_err(err, "metal: end_batch_and_wait without an active batch");
        return false;
    }
    bool ok = true;
    @autoreleasepool {
        if (impl_->enc) [impl_->enc endEncoding];
        if (impl_->poisoned) {
            // Nothing more from a poisoned batch reaches the GPU (an already
            // committed prefix is still waited on before scratch is freed).
            impl_->wait_pending(nullptr);
            set_err(err, impl_->poison_msg);
            ok = false;
        } else {
            id<MTLCommandBuffer> cb = impl_->cb;
            [cb commit];
            [cb waitUntilCompleted];
            // Every committed command buffer of the batch must have completed.
            ok = impl_->wait_pending(err);
            std::string e;
            if (!metal_command_status_ok(static_cast<int64_t>(cb.status), cb.error ? ns_err(cb.error) : std::string(),
                                         &e) &&
                ok) {
                ok = false;
                set_err(err, e);
            }
        }
        impl_->drop_batch();
    }
    return ok;
}

}  // namespace q4m
