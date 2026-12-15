// F_NOCACHE Engram gatherer, n-gram row hash and Layer-2 PLE reference.
#include "engram.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <thread>
#include <unordered_map>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "dequant.hpp"

// Reference arithmetic: never fuse multiply-adds (results must not depend on
// -ffp-contract or optimization level; chunked == single-step bit-exactly).
#pragma STDC FP_CONTRACT OFF

namespace q4m {

namespace {

void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

int sys_open_ro(const char* path) { return ::open(path, O_RDONLY | O_CLOEXEC); }
int sys_set_nocache(int fd) { return ::fcntl(fd, F_NOCACHE, 1); }
ssize_t sys_pread(int fd, void* buf, size_t n, off_t off) { return ::pread(fd, buf, n, off); }
int sys_close(int fd) { return ::close(fd); }

constexpr uint64_t kOffMax = static_cast<uint64_t>(std::numeric_limits<off_t>::max());

}  // namespace

// ---------------------------------------------------------------------------
// N-gram hash
// ---------------------------------------------------------------------------
void ple_build_context(std::span<const int32_t> seq, size_t pos, uint32_t ngram, int32_t eos, int32_t* ctx) {
    ctx[0] = seq[pos];
    for (uint32_t s = 1; s < ngram; ++s) {
        const bool missing = pos < s;
        const int32_t pred = missing ? -1 : seq[pos - s];
        if (missing || pred < 0 || pred == eos) {
            for (uint32_t r = s; r < ngram; ++r) ctx[r] = eos;
            return;
        }
        ctx[s] = pred;
    }
}

bool compute_ple_rows(std::span<const int32_t> tokens, std::span<const int32_t> prev_tokens, const Qwen4HParams& hp,
                      uint64_t n_rows, std::vector<uint32_t>* rows, std::string* err, size_t ple_layer_slot) {
    const uint32_t N = hp.ple_ngram_size;
    const uint32_t G = hp.ple_heads_per_ngram;
    const uint32_t H = hp.ple_n_heads;
    const uint64_t* mult = hp.ple_mult_for(ple_layer_slot);
    const uint64_t* offs = hp.ple_offsets_for(ple_layer_slot);
    const uint64_t* vocab = hp.ple_vocab_for(ple_layer_slot);
    if (N < 2 || G == 0 || H != (N - 1) * G || !mult || !offs || !vocab) {
        set_err(err, "compute_ple_rows: inconsistent PLE hparams");
        return false;
    }
    if (n_rows == 0 || n_rows > (1ull << 32)) {
        set_err(err, "compute_ple_rows: n_rows must be in [1, 2^32]");
        return false;
    }
    // Only the last N-1 history tokens can influence any window.
    const size_t keep = std::min<size_t>(prev_tokens.size(), N - 1);
    std::vector<int32_t> seq;
    seq.reserve(keep + tokens.size());
    seq.insert(seq.end(), prev_tokens.end() - static_cast<std::ptrdiff_t>(keep), prev_tokens.end());
    seq.insert(seq.end(), tokens.begin(), tokens.end());

    rows->assign(tokens.size() * H, 0);
    std::vector<int32_t> ctx(N);
    for (size_t t = 0; t < tokens.size(); ++t) {
        if (tokens[t] < 0) {
            set_err(err, "compute_ple_rows: negative token id " + std::to_string(tokens[t]) + " at position " +
                             std::to_string(t));
            return false;
        }
        ple_build_context(seq, keep + t, N, hp.ple_eos_token_id, ctx.data());
        for (uint32_t n = 2; n <= N; ++n) {
            uint64_t mixed = 0;
            for (uint32_t j = 0; j < n; ++j) mixed ^= static_cast<uint64_t>(ctx[j]) * mult[j];
            for (uint32_t g = 0; g < G; ++g) {
                const uint32_t h = (n - 2) * G + g;
                // W2: never let a hostile offset wrap the row id around 2^64.
                uint64_t row = 0;
                if (vocab[h] == 0 || !checked_add_u64(mixed % vocab[h], offs[h], &row)) {
                    set_err(err, "compute_ple_rows: head " + std::to_string(h) + " row id overflows (offset " +
                                     std::to_string(offs[h]) + ", vocab " + std::to_string(vocab[h]) + ")");
                    return false;
                }
                if (row >= n_rows) {
                    set_err(err, "compute_ple_rows: row " + std::to_string(row) + " for head " + std::to_string(h) +
                                     " is out of range (n_rows " + std::to_string(n_rows) + ")");
                    return false;
                }
                (*rows)[t * H + h] = static_cast<uint32_t>(row);
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// F_NOCACHE + pread table
// ---------------------------------------------------------------------------
EngramIo default_engram_io() { return EngramIo{sys_open_ro, sys_set_nocache, sys_pread, sys_close, true}; }

bool pread_exact(const EngramIo& io, int fd, void* buf, size_t n, uint64_t off, std::string* err) {
    uint64_t end = 0;
    if (!checked_add_u64(off, n, &end) || end > kOffMax) {
        set_err(err, "pread_exact: offset overflow");
        return false;
    }
    auto* p = static_cast<uint8_t*>(buf);
    size_t got = 0;
    while (got < n) {
        const ssize_t r = io.pread_fn(fd, p + got, n - got, static_cast<off_t>(off + got));
        if (r < 0) {
            const int e = errno;
            if (e == EINTR) continue;
            char ebuf[128] = {};
            const char* emsg = (::strerror_r(e, ebuf, sizeof(ebuf)) == 0) ? ebuf : "unknown error";
            set_err(err, std::string("pread failed: ") + emsg);
            return false;
        }
        if (r == 0) {
            set_err(err, "pread hit EOF after " + std::to_string(got) + " of " + std::to_string(n) + " bytes at offset " +
                             std::to_string(off));
            return false;
        }
        if (static_cast<size_t>(r) > n - got) {
            set_err(err, "pread returned more bytes than requested");
            return false;
        }
        got += static_cast<size_t>(r);
    }
    return true;
}

struct EngramTable::Pool {
    std::mutex mu;
    std::condition_variable ready, done;
    std::vector<std::thread> workers;
    uint64_t generation = 0;
    unsigned active = 0, remaining = 0;
    bool stop = false, pending = false, indexed = false;
    std::span<const uint32_t> rows;
    float* dst = nullptr;
    std::vector<size_t> jobs;
    std::vector<std::pair<size_t, size_t>> dups;
    std::vector<uint8_t> staging;
    std::atomic<bool> failed{false};
    std::string first_err;
    uint64_t completed = 0;

    void worker(EngramTable& table, unsigned id, uint64_t seen, std::vector<uint8_t> raw) {
        std::unique_lock lock(mu);
        for (;;) {
            ready.wait(lock, [&] { return stop || generation != seen; });
            if (stop) return;
            seen = generation;
            if (id >= active) continue;
            const size_t n = indexed ? jobs.size() : rows.size();
            const size_t begin = n * id / active, end = n * (id + 1) / active;
            lock.unlock();
            uint64_t count = 0;
            std::string error;
            try {
                for (size_t k = begin; k < end && !failed.load(std::memory_order_relaxed); ++k) {
                    const size_t i = indexed ? jobs[k] : k;
                    if (!table.read_row(rows[i], raw.data(), dst + i * table.row_elems_, &error)) {
                        if (!failed.exchange(true)) first_err = std::move(error);
                        break;
                    }
                    if (!staging.empty()) std::memcpy(staging.data() + k * raw.size(), raw.data(), raw.size());
                    ++count;
                }
            } catch (const std::exception& ex) {
                if (!failed.exchange(true)) {
                    try {
                        first_err = ex.what();
                    } catch (...) {
                    }
                }
            } catch (...) {
                failed.exchange(true);
            }
            lock.lock();
            completed += count;
            if (--remaining == 0) done.notify_one();
        }
    }

    ~Pool() {
        {
            std::lock_guard lock(mu);
            stop = true;
        }
        ready.notify_all();
        for (auto& t : workers) t.join();
    }
};

EngramTable::EngramTable() = default;
EngramTable::~EngramTable() { close(); }

void EngramTable::close() {
    if (pool_ && pool_->pending) wait_gather({sequence_}, nullptr);
    pool_.reset();
    std::vector<uint8_t>().swap(row_buf_);
    if (fd_ >= 0 && io_.close_fn) io_.close_fn(fd_);
    fd_ = -1;
    cache_free();
}

void EngramTable::cache_free() {
    // swap() releases the storage (clear() alone keeps the capacity).
    std::vector<uint8_t>().swap(cache_data_);
    std::vector<uint32_t>().swap(cache_tag_);
    std::vector<uint8_t>().swap(cache_meta_);
    cache_sets_ = 0;
    cache_hits_ = cache_misses_ = 0;
}

uint64_t EngramTable::cache_bytes() const {
    return static_cast<uint64_t>(cache_data_.capacity()) + static_cast<uint64_t>(cache_tag_.capacity()) * sizeof(uint32_t) +
           static_cast<uint64_t>(cache_meta_.capacity());
}

bool EngramTable::open(const GGUFModel& model, const Qwen4HParams& hp, std::string* err, const EngramIo& io,
                       uint64_t cache_budget) {
    close();
    scale_.clear();
    rows_read_ = bytes_read_ = 0;
    cache_hits_ = cache_misses_ = 0;
    if (cache_budget > kEngramMaxCacheBytes) {
        set_err(err, "EngramTable: cache_bytes exceeds the 4096 MiB cap");
        return false;
    }
    if (!io.open_ro || !io.set_nocache || !io.pread_fn || !io.close_fn) {
        set_err(err, "EngramTable: incomplete I/O table");
        return false;
    }
    io_ = io;
    const GGUFTensorInfo* ti = model.find_tensor(kEngramTensorName);
    if (!ti) {
        set_err(err, std::string("EngramTable: tensor '") + kEngramTensorName + "' not found");
        return false;
    }
    if (ti->n_dims < 2 || ti->ne[2] != 1 || ti->ne[3] != 1) {
        set_err(err, "EngramTable: per_layer_token_embd.weight must be 2-D");
        return false;
    }
    if (!dequant_supported(ti->type)) {
        set_err(err, std::string("EngramTable: unsupported Engram type ") + ggml_type_name(ti->type));
        return false;
    }
    if (ti->ne[1] > (1ull << 32)) {
        set_err(err, "EngramTable: row count exceeds uint32 row ids");
        return false;
    }
    type_ = ti->type;
    row_elems_ = ti->ne[0];
    n_rows_ = ti->ne[1];
    if (!ggml_row_bytes(type_, row_elems_, &row_bytes_) || row_bytes_ > (256ull << 20)) {
        set_err(err, "EngramTable: invalid row size");
        return false;
    }
    abs_offset_ = ti->abs_offset;
    tensor_end_ = ti->abs_offset + ti->nbytes;  // validated against file size by the parser
    path_ = model.shard_path(ti->shard_index);

    // Every head's row range must fit inside the table.
    for (size_t slot = 0; slot < hp.ple_layers.size(); ++slot) {
        const uint64_t* offs = hp.ple_offsets_for(slot);
        const uint64_t* vocab = hp.ple_vocab_for(slot);
        if (!offs || !vocab) {
            set_err(err, "EngramTable: inconsistent PLE hparams");
            return false;
        }
        for (uint32_t h = 0; h < hp.ple_n_heads; ++h) {
            uint64_t end = 0;
            if (!checked_add_u64(offs[h], vocab[h], &end) || end > n_rows_) {
                set_err(err, "EngramTable: PLE head " + std::to_string(h) + " rows [" + std::to_string(offs[h]) + ", " +
                                 std::to_string(offs[h] + vocab[h]) + ") exceed table rows " + std::to_string(n_rows_));
                return false;
            }
        }
    }
    if (hp.n_embd_per_layer != 0 && hp.n_embd_per_layer != row_elems_ &&
        static_cast<uint64_t>(hp.n_embd_per_layer) != row_elems_ * hp.ple_n_heads) {
        set_err(err, "EngramTable: embedding_length_per_layer " + std::to_string(hp.n_embd_per_layer) +
                         " matches neither the row width " + std::to_string(row_elems_) + " nor row width * ple_n_heads");
        return false;
    }

    // Optional scale tensor (small; one uncached read).
    if (const GGUFTensorInfo* sc = model.find_tensor(kEngramScaleName)) {
        if (sc->type != GGMLType::F32 && sc->type != GGMLType::F16 && sc->type != GGMLType::BF16) {
            set_err(err, "EngramTable: per_layer_token_embd.scale must be F32/F16/BF16");
            return false;
        }
        if (sc->n_elems != 1 && sc->n_elems != row_elems_) {
            set_err(err, "EngramTable: per_layer_token_embd.scale must have 1 or row_elems elements");
            return false;
        }
        const int sfd = io_.open_ro(model.shard_path(sc->shard_index).c_str());
        if (sfd < 0) {
            set_err(err, std::string("EngramTable: cannot open scale shard: ") + std::strerror(errno));
            return false;
        }
        if (io_.set_nocache(sfd) == -1) {
            io_.close_fn(sfd);
            set_err(err, "EngramTable: F_NOCACHE failed for scale shard");
            return false;
        }
        std::vector<uint8_t> raw(static_cast<size_t>(sc->nbytes));
        std::string e;
        const bool ok = pread_exact(io_, sfd, raw.data(), raw.size(), sc->abs_offset, &e);
        io_.close_fn(sfd);
        if (!ok) {
            set_err(err, "EngramTable: reading scale: " + e);
            return false;
        }
        scale_.resize(static_cast<size_t>(sc->n_elems));
        if (!dequant_row(sc->type, raw.data(), scale_.data(), static_cast<int64_t>(sc->n_elems), &e)) {
            set_err(err, "EngramTable: scale: " + e);
            return false;
        }
    }

    const int fd = io_.open_ro(path_.c_str());
    if (fd < 0) {
        set_err(err, "EngramTable: cannot open " + path_ + ": " + std::strerror(errno));
        return false;
    }
    if (io_.set_nocache(fd) == -1) {
        const int e = errno;
        io_.close_fn(fd);
        set_err(err, "EngramTable: fcntl(F_NOCACHE) failed on " + path_ + ": " + std::strerror(e) +
                         " (refusing cached I/O for the Engram table)");
        return false;
    }
    fd_ = fd;
    row_buf_.assign(static_cast<size_t>(row_bytes_), 0);

    // Opt-in raw-row cache: 2 ways per set, each way = row_bytes_ of raw
    // quantized data + a 4-byte row-id tag, plus 1 metadata byte per set.
    // Everything (data, tags, metadata) fits inside cache_budget.
    if (cache_budget > 0) {
        const uint64_t per_set = 2 * (row_bytes_ + sizeof(uint32_t)) + 1;
        const uint64_t sets = cache_budget / per_set;
        if (sets > 0) {
            try {
                cache_data_.resize(static_cast<size_t>(2 * sets * row_bytes_));
                cache_tag_.resize(static_cast<size_t>(2 * sets));
                cache_meta_.resize(static_cast<size_t>(sets));
                cache_data_.shrink_to_fit();
                cache_tag_.shrink_to_fit();
                cache_meta_.shrink_to_fit();
            } catch (const std::bad_alloc&) {
                cache_free();
                close();
                set_err(err, "EngramTable: cannot allocate the " + std::to_string(cache_budget) + "-byte row cache");
                return false;
            }
            cache_sets_ = sets;
            if (cache_bytes() > cache_budget) {  // defensive: never exceed the opt-in budget
                close();
                set_err(err, "EngramTable: row cache allocation exceeds its budget");
                return false;
            }
        }
    }
    return true;
}

bool EngramTable::check_row(uint64_t row, std::string* err) const {
    if (row >= n_rows_) {
        set_err(err, "EngramTable::gather_rows: row " + std::to_string(row) + " >= n_rows " + std::to_string(n_rows_));
        return false;
    }
    const uint64_t off = abs_offset_ + row * row_bytes_;  // < tensor_end_ <= file size: no overflow
    if (off + row_bytes_ > tensor_end_) {
        set_err(err, "EngramTable::gather_rows: row outside tensor bounds");
        return false;
    }
    return true;
}

bool EngramTable::decode_row(const uint8_t* raw, float* out, std::string* err) const {
    if (!dequant_row(type_, raw, out, static_cast<int64_t>(row_elems_), err)) return false;
    if (scale_.size() == 1) {
        const float s = scale_[0];
        for (uint64_t k = 0; k < row_elems_; ++k) out[k] *= s;
    } else if (!scale_.empty()) {
        for (uint64_t k = 0; k < row_elems_; ++k) out[k] *= scale_[k];
    }
    return true;
}

// Thread-safe when io_.thread_safe: touches only `raw`, `out` and const state.
bool EngramTable::read_row(uint64_t row, uint8_t* raw, float* out, std::string* err) const {
    return pread_exact(io_, fd_, raw, static_cast<size_t>(row_bytes_), abs_offset_ + row * row_bytes_, err) &&
           decode_row(raw, out, err);
}

const uint8_t* EngramTable::cache_lookup(uint32_t row) {
    const uint64_t set = row % cache_sets_;
    uint8_t& meta = cache_meta_[static_cast<size_t>(set)];
    for (uint64_t w = 0; w < 2; ++w) {
        const size_t way = static_cast<size_t>(2 * set + w);
        if ((meta & (1u << w)) && cache_tag_[way] == row) {
            // The other way becomes least recently used.
            meta = static_cast<uint8_t>(w == 0 ? (meta | 4u) : (meta & ~4u));
            return cache_data_.data() + way * row_bytes_;
        }
    }
    return nullptr;
}

void EngramTable::cache_insert(uint32_t row, const uint8_t* raw) {
    const uint64_t set = row % cache_sets_;
    uint8_t& meta = cache_meta_[static_cast<size_t>(set)];
    uint64_t w = 0;
    if (!(meta & 1u)) {
        w = 0;
    } else if (!(meta & 2u)) {
        w = 1;
    } else {
        w = (meta & 4u) ? 1 : 0;  // evict the LRU way
    }
    const size_t way = static_cast<size_t>(2 * set + w);
    std::memcpy(cache_data_.data() + way * row_bytes_, raw, static_cast<size_t>(row_bytes_));
    cache_tag_[way] = row;
    meta = static_cast<uint8_t>(meta | (1u << w));
    meta = static_cast<uint8_t>(w == 0 ? (meta | 4u) : (meta & ~4u));
}

bool EngramTable::check_extent(std::string* err) const {
    struct stat st{};
    if (::fstat(fd_, &st) || st.st_size < 0 || uint64_t(st.st_size) < tensor_end_) {
        set_err(err, "EngramTable: missing or truncated table");
        return false;
    }
    return true;
}

bool EngramTable::gather_rows(std::span<const uint32_t> rows, float* dst, std::string* err) {
    if (fd_ < 0 || (!dst && !rows.empty()) || (pool_ && pool_->pending)) {
        set_err(err, "EngramTable::gather_rows: table is not open, busy or missing destination");
        return false;
    }
    if (!cache_sets_ && (!io_.thread_safe || rows.size() < kEngramParallelMinRows)) {
        for (size_t i = 0; i < rows.size(); ++i) {
            if (!check_row(rows[i], err) || !read_row(rows[i], row_buf_.data(), dst + i * row_elems_, err)) return false;
            ++rows_read_;
            bytes_read_ += row_bytes_;
        }
        return true;
    }
    GatherTicket ticket;
    return submit_gather(rows, dst, &ticket, err) && wait_gather(ticket, err);
}

bool EngramTable::submit_gather(std::span<const uint32_t> rows, float* dst, GatherTicket* ticket, std::string* err,
                                bool coalesce) {
    if (!ticket || fd_ < 0 || (!dst && !rows.empty()) || (pool_ && pool_->pending)) {
        set_err(err, "EngramTable: invalid or overlapping gather");
        return false;
    }
    for (uint32_t row : rows) if (!check_row(row, err)) return false;
    if (!pool_) pool_ = std::make_unique<Pool>();
    Pool& p = *pool_;
    auto& jobs = p.jobs;
    auto& dups = p.dups;
    jobs.clear();
    dups.clear();
    const bool cache_on = cache_sets_ > 0;
    // Cache lookups and ordered insertion are confined to the producer.
    p.indexed = cache_on || coalesce;
    if (p.indexed) {
        std::unordered_map<uint32_t, size_t> first_miss;
        for (size_t i = 0; i < rows.size(); ++i) {
            const uint32_t row = rows[i];
            if (const uint8_t* raw = cache_on ? cache_lookup(row) : nullptr) {
                if (!decode_row(raw, dst + i * row_elems_, err)) return false;
                ++cache_hits_;
                continue;
            }
            const auto [it, inserted] = first_miss.emplace(row, i);
            if (inserted) {
                jobs.push_back(i);
                if (cache_on) ++cache_misses_;
            } else {
                dups.emplace_back(i, it->second);
                if (cache_on) ++cache_hits_;
            }
        }
        if (cache_on) p.staging.resize(jobs.size() * row_bytes_);
    }
    const size_t n = p.indexed ? jobs.size() : rows.size();
    const unsigned workers = io_.thread_safe && n >= kEngramParallelMinRows
        ? std::min(kEngramMaxGatherThreads, std::max(1u, std::thread::hardware_concurrency())) : 1u;
    {
        std::lock_guard lock(p.mu);
        while (p.workers.size() < workers) {
            try {
                p.workers.emplace_back(&Pool::worker, &p, std::ref(*this), unsigned(p.workers.size()),
                                       p.generation, std::vector<uint8_t>(row_bytes_));
            } catch (const std::system_error& e) {
                if (!p.workers.empty()) break;
                set_err(err, std::string("EngramTable: cannot start worker: ") + e.what());
                return false;
            }
        }
        p.rows = rows;
        p.dst = dst;
        p.completed = 0;
        p.failed = false;
        p.pending = true;
        p.active = p.remaining = std::min(workers, unsigned(p.workers.size()));
        ticket->id = p.generation = ++sequence_;
    }
    p.ready.notify_all();
    return true;
}

bool EngramTable::wait_gather(GatherTicket ticket, std::string* err) {
    if (!pool_ || !pool_->pending || ticket.id != sequence_) {
        set_err(err, "EngramTable: invalid gather ticket");
        return false;
    }
    Pool& p = *pool_;
    std::unique_lock lock(p.mu);
    p.done.wait(lock, [&] { return !p.remaining; });
    p.pending = false;
    rows_read_ += p.completed;
    bytes_read_ += p.completed * row_bytes_;
    if (p.failed) {
        set_err(err, p.first_err.empty() ? std::string("EngramTable::gather_rows: worker failed") : p.first_err);
    } else if (p.indexed) {
        for (const auto& [i, src] : p.dups)
            std::memcpy(p.dst + i * row_elems_, p.dst + src * row_elems_, row_elems_ * sizeof(float));
        if (cache_sets_) {
            for (size_t k = 0; k < p.jobs.size(); ++k)
                cache_insert(p.rows[p.jobs[k]], p.staging.data() + k * row_bytes_);
        }
    }
    std::vector<uint8_t>().swap(p.staging);
    p.rows = {};
    p.dst = nullptr;
    return !p.failed;
}

// ---------------------------------------------------------------------------
// PLE forward
// ---------------------------------------------------------------------------
PleDims PleDims::from_hparams(const Qwen4HParams& hp, uint64_t ple_head_dim) {
    PleDims d;
    d.n_embd = hp.n_embd;
    d.n_streams = hp.hc_count;
    const uint64_t e = ple_head_dim * hp.ple_n_heads;
    d.emb_dim = e > std::numeric_limits<uint32_t>::max() ? 0 : static_cast<uint32_t>(e);
    d.conv_kernel = hp.ple_conv_kernel;
    d.dilation = hp.ple_dilation;
    d.eps = hp.rms_eps;
    return d;
}

void PleConvState::init(const PleDims& dims) {
    hist_len_ = dims.hist_len();
    channels_ = dims.channels();
    buf_.assign(static_cast<size_t>(hist_len_) * channels_, 0.0f);
    head_ = 0;
}

void PleConvState::reset() {
    std::fill(buf_.begin(), buf_.end(), 0.0f);
    head_ = 0;
}

float PleConvState::at(uint32_t lag, uint32_t ch) const {
    // head_ is the slot the next frame will occupy; lag 1 is head_ - 1.
    const uint32_t slot = (head_ + hist_len_ - lag) % hist_len_;
    return buf_[static_cast<size_t>(slot) * channels_ + ch];
}

void PleConvState::push(const float* frame) {
    if (hist_len_ == 0) return;
    std::memcpy(&buf_[static_cast<size_t>(head_) * channels_], frame, sizeof(float) * channels_);
    head_ = (head_ + 1) % hist_len_;
}

double ple_signed_sqrt_gate(double s) {
    const double sgn = (s > 0.0) ? 1.0 : (s < 0.0 ? -1.0 : 0.0);
    const double mag = std::sqrt(std::max(std::fabs(s), 1e-6));
    const double z = sgn * mag;
    return 1.0 / (1.0 + std::exp(-z));
}

namespace {

// y[g*n + d] = x[g*n + d] / sqrt(mean_g(x^2) + eps) * w[(g*n + d) mod w_len]
void grouped_rms_norm(const float* x, const float* w, size_t w_len, uint32_t n, uint32_t groups, double eps, float* y) {
    for (uint32_t g = 0; g < groups; ++g) {
        const float* xg = x + static_cast<size_t>(g) * n;
        double ss = 0.0;
        for (uint32_t d = 0; d < n; ++d) ss += static_cast<double>(xg[d]) * static_cast<double>(xg[d]);
        const double inv = 1.0 / std::sqrt(ss / static_cast<double>(n) + eps);
        for (uint32_t d = 0; d < n; ++d) {
            const size_t i = static_cast<size_t>(g) * n + d;
            y[i] = static_cast<float>(static_cast<double>(xg[d]) * inv * static_cast<double>(w[i % w_len]));
        }
    }
}

void matvec(const float* W, const float* x, uint32_t out, uint32_t in, float* y) {
    for (uint32_t o = 0; o < out; ++o) {
        const float* row = W + static_cast<size_t>(o) * in;
        double acc = 0.0;
        for (uint32_t i = 0; i < in; ++i) acc += static_cast<double>(row[i]) * static_cast<double>(x[i]);
        y[o] = static_cast<float>(acc);
    }
}

double silu(double x) { return x / (1.0 + std::exp(-x)); }

}  // namespace

bool ple_layer_forward(const PleDims& dims, const PleWeights& w, const float* hidden, const float* emb, size_t n_tokens,
                       PleConvState* state, float* hidden_out, std::string* err) {
    const uint32_t n = dims.n_embd, S = dims.n_streams, C = dims.channels(), E = dims.emb_dim, K = dims.conv_kernel;
    if (n == 0 || S == 0 || E == 0 || K == 0 || dims.dilation == 0 || !(dims.eps > 0.0f)) {
        set_err(err, "ple_layer_forward: invalid dims");
        return false;
    }
    if (static_cast<uint64_t>(n) * S > std::numeric_limits<uint32_t>::max() ||
        static_cast<uint64_t>(K - 1) * dims.dilation > (1u << 20)) {
        set_err(err, "ple_layer_forward: dims too large");
        return false;
    }
    auto norm_len_ok = [&](const float* p, size_t len) { return p && (len == C || len == n); };
    if (!w.key || !w.value || !w.conv || !norm_len_ok(w.norm_key, w.norm_key_len) ||
        !norm_len_ok(w.norm_query, w.norm_query_len) || !norm_len_ok(w.norm_conv, w.norm_conv_len)) {
        set_err(err, "ple_layer_forward: missing weights or norm weight length is neither channels nor n_embd");
        return false;
    }
    if (!state || state->hist_len() != dims.hist_len() || state->channels() != C) {
        set_err(err, "ple_layer_forward: conv state not initialized for these dims");
        return false;
    }
    if (!hidden || !emb || !hidden_out) {
        set_err(err, "ple_layer_forward: null input/output");
        return false;
    }

    std::vector<float> key(C), value(n), k_n(C), q_n(C), gated(C), normed(C);
    std::vector<double> gate(S);
    const double eps = static_cast<double>(dims.eps);
    const double inv_sqrt_n = 1.0 / std::sqrt(static_cast<double>(n));
    for (size_t t = 0; t < n_tokens; ++t) {
        const float* h = hidden + t * C;
        const float* e = emb + t * E;
        float* out = hidden_out + t * C;

        matvec(w.key, e, C, E, key.data());
        matvec(w.value, e, n, E, value.data());
        grouped_rms_norm(key.data(), w.norm_key, w.norm_key_len, n, S, eps, k_n.data());
        grouped_rms_norm(h, w.norm_query, w.norm_query_len, n, S, eps, q_n.data());
        for (uint32_t c = 0; c < S; ++c) {
            double dot = 0.0;
            for (uint32_t d = 0; d < n; ++d) {
                dot += static_cast<double>(k_n[c * n + d]) * static_cast<double>(q_n[c * n + d]);
            }
            const double s = dot * inv_sqrt_n;
            if (!std::isfinite(s)) {
                set_err(err, "ple_layer_forward: non-finite gate score at token " + std::to_string(t));
                return false;
            }
            gate[c] = ple_signed_sqrt_gate(s);
        }
        for (uint32_t c = 0; c < S; ++c) {
            for (uint32_t d = 0; d < n; ++d) {
                gated[c * n + d] = static_cast<float>(static_cast<double>(value[d]) * gate[c]);
            }
        }
        grouped_rms_norm(gated.data(), w.norm_conv, w.norm_conv_len, n, S, eps, normed.data());
        for (uint32_t ch = 0; ch < C; ++ch) {
            const float* wc = w.conv + static_cast<size_t>(ch) * K;
            // conv_out[ch, t] = silu(sum_k w[k, ch] * x[ch, t - (K - 1 - k) * dilation])
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                const uint32_t lag = (K - 1 - k) * dims.dilation;
                const float x = lag == 0 ? normed[ch] : state->at(lag, ch);
                acc += static_cast<double>(wc[k]) * static_cast<double>(x);
            }
            const double conv_out = silu(acc);
            out[ch] = static_cast<float>(static_cast<double>(h[ch]) + static_cast<double>(gated[ch]) + conv_out);
        }
        state->push(normed.data());
    }
    return true;
}

}  // namespace q4m
