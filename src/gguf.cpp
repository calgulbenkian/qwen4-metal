// GGUF v3 parser + qwen4exp hparam loader. See gguf.hpp for the contract.
#include "gguf.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <unordered_set>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace q4m {

namespace {

constexpr uint32_t kGGUFMagic = 0x46554747u;  // "GGUF" little-endian
constexpr uint32_t kGGUFVersion = 3;
constexpr uint64_t kInt64Max = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
constexpr uint32_t kMaxBlockCount = 4096;  // W1 cap on qwen4exp.block_count

void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

std::string u64s(uint64_t v) { return std::to_string(v); }

const GGMLTypeTraits kTraits[] = {
    /* 0 F32     */ {"F32", 1, 4},
    /* 1 F16     */ {"F16", 1, 2},
    /* 2 Q4_0    */ {"Q4_0", 32, 18},
    /* 3 Q4_1    */ {"Q4_1", 32, 20},
    /* 4 removed */ {nullptr, 0, 0},
    /* 5 removed */ {nullptr, 0, 0},
    /* 6 Q5_0    */ {"Q5_0", 32, 22},
    /* 7 Q5_1    */ {"Q5_1", 32, 24},
    /* 8 Q8_0    */ {"Q8_0", 32, 34},
    /* 9 Q8_1    */ {"Q8_1", 32, 36},
    /* 10 Q2_K   */ {"Q2_K", 256, 84},
    /* 11 Q3_K   */ {"Q3_K", 256, 110},
    /* 12 Q4_K   */ {"Q4_K", 256, 144},
    /* 13 Q5_K   */ {"Q5_K", 256, 176},
    /* 14 Q6_K   */ {"Q6_K", 256, 210},
    /* 15 Q8_K   */ {"Q8_K", 256, 292},
    /* 16 IQ2_XXS*/ {"IQ2_XXS", 256, 66},
    /* 17 IQ2_XS */ {"IQ2_XS", 256, 74},
    /* 18 IQ3_XXS*/ {"IQ3_XXS", 256, 98},
    /* 19 IQ1_S  */ {"IQ1_S", 256, 50},
    /* 20 IQ4_NL */ {"IQ4_NL", 32, 18},
    /* 21 IQ3_S  */ {"IQ3_S", 256, 110},
    /* 22 IQ2_S  */ {"IQ2_S", 256, 82},
    /* 23 IQ4_XS */ {"IQ4_XS", 256, 136},
    /* 24 I8     */ {"I8", 1, 1},
    /* 25 I16    */ {"I16", 1, 2},
    /* 26 I32    */ {"I32", 1, 4},
    /* 27 I64    */ {"I64", 1, 8},
    /* 28 F64    */ {"F64", 1, 8},
    /* 29 IQ1_M  */ {"IQ1_M", 256, 56},
    /* 30 BF16   */ {"BF16", 1, 2},
};
constexpr uint32_t kNumTraits = sizeof(kTraits) / sizeof(kTraits[0]);

// Buffered, bounds-checked sequential reader over a file descriptor using
// pread(). Every read is checked against the file size before any copy.
class FileReader {
public:
    FileReader(int fd, uint64_t size) : fd_(fd), size_(size) {}

    uint64_t pos() const { return pos_; }
    uint64_t remaining() const { return size_ - pos_; }

    bool read(void* dst, uint64_t n, const char* what, std::string* err) {
        if (n > remaining()) {
            set_err(err, std::string("truncated GGUF: need ") + u64s(n) + " bytes for " + what + " at offset " +
                             u64s(pos_) + ", file size " + u64s(size_));
            return false;
        }
        auto* out = static_cast<uint8_t*>(dst);
        while (n > 0) {
            if (pos_ < buf_start_ || pos_ >= buf_start_ + buf_len_) {
                if (!fill(err)) return false;
            }
            const uint64_t off = pos_ - buf_start_;
            const uint64_t avail = buf_len_ - off;
            const uint64_t take = std::min<uint64_t>(avail, n);
            std::memcpy(out, buf_.data() + off, static_cast<size_t>(take));
            out += take;
            pos_ += take;
            n -= take;
        }
        return true;
    }

    template <typename T>
    bool read_pod(T* v, const char* what, std::string* err) {
        return read(v, sizeof(T), what, err);
    }

private:
    bool fill(std::string* err) {
        static constexpr uint64_t kChunk = 256 * 1024;
        const uint64_t want = std::min<uint64_t>(kChunk, size_ - pos_);
        buf_.resize(static_cast<size_t>(want));
        uint64_t got = 0;
        while (got < want) {
            const ssize_t r = ::pread(fd_, buf_.data() + got, static_cast<size_t>(want - got),
                                      static_cast<off_t>(pos_ + got));
            if (r < 0) {
                if (errno == EINTR) continue;
                set_err(err, std::string("pread failed: ") + std::strerror(errno));
                return false;
            }
            if (r == 0) {
                set_err(err, "unexpected EOF while reading GGUF header at offset " + u64s(pos_ + got));
                return false;
            }
            got += static_cast<uint64_t>(r);
        }
        buf_start_ = pos_;
        buf_len_ = want;
        return true;
    }

    int fd_;
    uint64_t size_;
    uint64_t pos_ = 0;
    std::vector<uint8_t> buf_;
    uint64_t buf_start_ = 0;
    uint64_t buf_len_ = 0;
};

struct FdCloser {
    int fd;
    ~FdCloser() {
        if (fd >= 0) ::close(fd);
    }
};

uint64_t scalar_size(GGUFValueType t) {
    switch (t) {
        case GGUFValueType::UINT8:
        case GGUFValueType::INT8:
        case GGUFValueType::BOOL: return 1;
        case GGUFValueType::UINT16:
        case GGUFValueType::INT16: return 2;
        case GGUFValueType::UINT32:
        case GGUFValueType::INT32:
        case GGUFValueType::FLOAT32: return 4;
        case GGUFValueType::UINT64:
        case GGUFValueType::INT64:
        case GGUFValueType::FLOAT64: return 8;
        case GGUFValueType::STRING:
        case GGUFValueType::ARRAY: return 0;
    }
    return 0;
}

bool valid_value_type(uint32_t t) { return t <= static_cast<uint32_t>(GGUFValueType::FLOAT64); }

bool read_string(FileReader& r, std::string* out, const GGUFLimits& lim, const char* what, std::string* err) {
    uint64_t len = 0;
    if (!r.read_pod(&len, what, err)) return false;
    if (len > lim.max_string_len) {
        set_err(err, std::string("GGUF string length ") + u64s(len) + " exceeds limit for " + what);
        return false;
    }
    if (len > r.remaining()) {
        set_err(err, std::string("truncated GGUF: string length ") + u64s(len) + " exceeds remaining " +
                         u64s(r.remaining()) + " bytes for " + what);
        return false;
    }
    out->assign(static_cast<size_t>(len), '\0');
    return len == 0 || r.read(out->data(), len, what, err);
}

// Reads a scalar of `t` into the value's u64/i64/f64 slot.
bool read_scalar(FileReader& r, GGUFValueType t, uint64_t* u, int64_t* i, double* f, const char* what,
                 std::string* err) {
    switch (t) {
        case GGUFValueType::UINT8: { uint8_t v; if (!r.read_pod(&v, what, err)) return false; *u = v; return true; }
        case GGUFValueType::INT8: { int8_t v; if (!r.read_pod(&v, what, err)) return false; *i = v; return true; }
        case GGUFValueType::UINT16: { uint16_t v; if (!r.read_pod(&v, what, err)) return false; *u = v; return true; }
        case GGUFValueType::INT16: { int16_t v; if (!r.read_pod(&v, what, err)) return false; *i = v; return true; }
        case GGUFValueType::UINT32: { uint32_t v; if (!r.read_pod(&v, what, err)) return false; *u = v; return true; }
        case GGUFValueType::INT32: { int32_t v; if (!r.read_pod(&v, what, err)) return false; *i = v; return true; }
        case GGUFValueType::UINT64: { uint64_t v; if (!r.read_pod(&v, what, err)) return false; *u = v; return true; }
        case GGUFValueType::INT64: { int64_t v; if (!r.read_pod(&v, what, err)) return false; *i = v; return true; }
        case GGUFValueType::FLOAT32: { float v; if (!r.read_pod(&v, what, err)) return false; *f = v; return true; }
        case GGUFValueType::FLOAT64: { double v; if (!r.read_pod(&v, what, err)) return false; *f = v; return true; }
        case GGUFValueType::BOOL: {
            uint8_t v;
            if (!r.read_pod(&v, what, err)) return false;
            if (v > 1) {
                set_err(err, std::string("invalid GGUF bool byte ") + u64s(v) + " for " + what);
                return false;
            }
            *u = v;
            return true;
        }
        case GGUFValueType::STRING:
        case GGUFValueType::ARRAY: break;
    }
    set_err(err, std::string("internal: read_scalar on non-scalar type for ") + what);
    return false;
}

bool read_value(FileReader& r, GGUFValueType t, GGUFValue* v, const GGUFLimits& lim, const std::string& key,
                std::string* err) {
    v->type = t;
    const char* what = key.c_str();
    if (t == GGUFValueType::STRING) return read_string(r, &v->str, lim, what, err);
    if (t != GGUFValueType::ARRAY) return read_scalar(r, t, &v->u64, &v->i64, &v->f64, what, err);

    uint32_t et_raw = 0;
    if (!r.read_pod(&et_raw, what, err)) return false;
    if (!valid_value_type(et_raw)) {
        set_err(err, "invalid GGUF array element type " + u64s(et_raw) + " for key " + key);
        return false;
    }
    const auto et = static_cast<GGUFValueType>(et_raw);
    if (et == GGUFValueType::ARRAY) {
        set_err(err, "nested GGUF arrays are not supported (key " + key + ")");
        return false;
    }
    v->arr_type = et;
    uint64_t n = 0;
    if (!r.read_pod(&n, what, err)) return false;
    if (n > lim.max_array_len) {
        set_err(err, "GGUF array length " + u64s(n) + " exceeds limit for key " + key);
        return false;
    }
    // Minimum bytes the array occupies: elem size, or 8 (length prefix) per string.
    const uint64_t min_elem = (et == GGUFValueType::STRING) ? 8 : scalar_size(et);
    uint64_t min_bytes = 0;
    if (!checked_mul_u64(n, min_elem, &min_bytes) || min_bytes > r.remaining()) {
        set_err(err, "truncated GGUF: array of " + u64s(n) + " elements exceeds remaining " + u64s(r.remaining()) +
                         " bytes for key " + key);
        return false;
    }
    const size_t ns = static_cast<size_t>(n);
    if (et == GGUFValueType::STRING) {
        v->arr_str.resize(ns);
        for (size_t k = 0; k < ns; ++k) {
            if (!read_string(r, &v->arr_str[k], lim, what, err)) return false;
        }
        return true;
    }
    if (gguf_type_is_float(et)) {
        v->arr_f.resize(ns);
        for (size_t k = 0; k < ns; ++k) {
            uint64_t u = 0; int64_t i = 0;
            if (!read_scalar(r, et, &u, &i, &v->arr_f[k], what, err)) return false;
        }
    } else if (gguf_type_is_signed(et)) {
        v->arr_i.resize(ns);
        for (size_t k = 0; k < ns; ++k) {
            uint64_t u = 0; double f = 0;
            if (!read_scalar(r, et, &u, &v->arr_i[k], &f, what, err)) return false;
        }
    } else {
        v->arr_u.resize(ns);
        for (size_t k = 0; k < ns; ++k) {
            int64_t i = 0; double f = 0;
            if (!read_scalar(r, et, &v->arr_u[k], &i, &f, what, err)) return false;
        }
    }
    return true;
}

// Scalar integer view (unsigned / signed types only; BOOL and floats rejected).
bool scalar_as_u64(const GGUFValue& v, uint64_t* out) {
    if (v.type == GGUFValueType::BOOL || v.is_array()) return false;
    if (gguf_type_is_unsigned(v.type)) { *out = v.u64; return true; }
    if (gguf_type_is_signed(v.type)) {
        if (v.i64 < 0) return false;
        *out = static_cast<uint64_t>(v.i64);
        return true;
    }
    return false;
}

bool scalar_as_i64(const GGUFValue& v, int64_t* out) {
    if (v.type == GGUFValueType::BOOL || v.is_array()) return false;
    if (gguf_type_is_signed(v.type)) { *out = v.i64; return true; }
    if (gguf_type_is_unsigned(v.type)) {
        if (v.u64 > kInt64Max) return false;
        *out = static_cast<int64_t>(v.u64);
        return true;
    }
    return false;
}

}  // namespace

// ---------------------------------------------------------------------------
// Type helpers
// ---------------------------------------------------------------------------
const GGMLTypeTraits* ggml_type_traits(uint32_t type_id) {
    if (type_id >= kNumTraits) return nullptr;
    const GGMLTypeTraits* t = &kTraits[type_id];
    return t->name ? t : nullptr;
}

const char* ggml_type_name(GGMLType t) {
    const GGMLTypeTraits* tr = ggml_type_traits(static_cast<uint32_t>(t));
    return tr ? tr->name : "UNKNOWN";
}

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t* out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) return false;
    *out = a + b;
    return true;
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t* out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    *out = a * b;
    return true;
}

bool ggml_row_bytes(GGMLType type, uint64_t n_elems, uint64_t* out_bytes) {
    const GGMLTypeTraits* tr = ggml_type_traits(static_cast<uint32_t>(type));
    if (!tr || n_elems % tr->block_size != 0) return false;
    return checked_mul_u64(n_elems / tr->block_size, tr->type_size, out_bytes);
}

const char* gguf_value_type_name(GGUFValueType t) {
    switch (t) {
        case GGUFValueType::UINT8: return "u8";
        case GGUFValueType::INT8: return "i8";
        case GGUFValueType::UINT16: return "u16";
        case GGUFValueType::INT16: return "i16";
        case GGUFValueType::UINT32: return "u32";
        case GGUFValueType::INT32: return "i32";
        case GGUFValueType::FLOAT32: return "f32";
        case GGUFValueType::BOOL: return "bool";
        case GGUFValueType::STRING: return "str";
        case GGUFValueType::ARRAY: return "arr";
        case GGUFValueType::UINT64: return "u64";
        case GGUFValueType::INT64: return "i64";
        case GGUFValueType::FLOAT64: return "f64";
    }
    return "?";
}

bool gguf_type_is_unsigned(GGUFValueType t) {
    return t == GGUFValueType::UINT8 || t == GGUFValueType::UINT16 || t == GGUFValueType::UINT32 ||
           t == GGUFValueType::UINT64 || t == GGUFValueType::BOOL;
}
bool gguf_type_is_signed(GGUFValueType t) {
    return t == GGUFValueType::INT8 || t == GGUFValueType::INT16 || t == GGUFValueType::INT32 ||
           t == GGUFValueType::INT64;
}
bool gguf_type_is_float(GGUFValueType t) { return t == GGUFValueType::FLOAT32 || t == GGUFValueType::FLOAT64; }

uint64_t GGUFValue::array_size() const {
    if (!is_array()) return 0;
    if (arr_type == GGUFValueType::STRING) return arr_str.size();
    if (gguf_type_is_float(arr_type)) return arr_f.size();
    if (gguf_type_is_signed(arr_type)) return arr_i.size();
    return arr_u.size();
}

const GGUFValue* GGUFShard::find(const std::string& key) const {
    for (const auto& kv_pair : kv) {
        if (kv_pair.key == key) return &kv_pair.value;
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// Shard parsing
// ---------------------------------------------------------------------------
bool gguf_parse_shard(const std::string& path, GGUFShard* out, std::string* err, const GGUFLimits& lim) {
    *out = GGUFShard();
    out->path = path;
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        set_err(err, "cannot open " + path + ": " + std::strerror(errno));
        return false;
    }
    FdCloser closer{fd};
    if (::fcntl(fd, F_NOCACHE, 1) == -1) {
        set_err(err, "F_NOCACHE failed on " + path + ": " + std::strerror(errno));
        return false;
    }
    struct stat st;
    if (::fstat(fd, &st) != 0) {
        set_err(err, "fstat failed on " + path + ": " + std::strerror(errno));
        return false;
    }
    if (!S_ISREG(st.st_mode) || st.st_size < 0) {
        set_err(err, path + " is not a regular file");
        return false;
    }
    out->file_size = static_cast<uint64_t>(st.st_size);
    FileReader r(fd, out->file_size);
    std::string e;
    auto fail = [&](const std::string& msg) {
        set_err(err, path + ": " + msg);
        return false;
    };

    uint32_t magic = 0;
    if (!r.read_pod(&magic, "magic", &e)) return fail(e);
    if (magic != kGGUFMagic) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "bad GGUF magic 0x%08x (expected 0x%08x)", magic, kGGUFMagic);
        return fail(buf);
    }
    if (!r.read_pod(&out->version, "version", &e)) return fail(e);
    if (out->version != kGGUFVersion) {
        return fail("unsupported GGUF version " + u64s(out->version) + " (only v3 is supported)");
    }
    if (!r.read_pod(&out->n_tensors, "n_tensors", &e)) return fail(e);
    if (!r.read_pod(&out->n_kv, "n_kv", &e)) return fail(e);
    if (out->n_tensors > lim.max_tensors) return fail("tensor count " + u64s(out->n_tensors) + " exceeds limit");
    if (out->n_kv > lim.max_kv) return fail("kv count " + u64s(out->n_kv) + " exceeds limit");

    std::unordered_set<std::string> seen_keys;
    for (uint64_t k = 0; k < out->n_kv; ++k) {
        GGUFKV kv;
        if (!read_string(r, &kv.key, lim, "kv key", &e)) return fail(e);
        if (kv.key.empty()) return fail("empty kv key at index " + u64s(k));
        if (!seen_keys.insert(kv.key).second) return fail("duplicate kv key '" + kv.key + "'");
        uint32_t t_raw = 0;
        if (!r.read_pod(&t_raw, "kv type", &e)) return fail(e);
        if (!valid_value_type(t_raw)) return fail("invalid kv value type " + u64s(t_raw) + " for key '" + kv.key + "'");
        if (!read_value(r, static_cast<GGUFValueType>(t_raw), &kv.value, lim, kv.key, &e)) return fail(e);
        out->kv.push_back(std::move(kv));
    }

    out->alignment = 32;
    if (const GGUFValue* a = out->find("general.alignment")) {
        uint64_t al = 0;
        if (!scalar_as_u64(*a, &al)) return fail("general.alignment must be an unsigned integer");
        if (al == 0 || al > 0xFFFFFFFFull || (al & (al - 1)) != 0) {
            return fail("general.alignment " + u64s(al) + " is not a non-zero power of two");
        }
        out->alignment = static_cast<uint32_t>(al);
    }

    std::unordered_set<std::string> seen_names;
    for (uint64_t k = 0; k < out->n_tensors; ++k) {
        GGUFTensorInfo ti;
        if (!read_string(r, &ti.name, lim, "tensor name", &e)) return fail(e);
        if (ti.name.empty()) return fail("empty tensor name at index " + u64s(k));
        if (!seen_names.insert(ti.name).second) return fail("duplicate tensor name '" + ti.name + "'");
        if (!r.read_pod(&ti.n_dims, "n_dims", &e)) return fail(e);
        if (ti.n_dims < 1 || ti.n_dims > 4) {
            return fail("tensor '" + ti.name + "' has n_dims " + u64s(ti.n_dims) + " (must be 1..4)");
        }
        uint64_t n_elems = 1;
        for (uint32_t d = 0; d < ti.n_dims; ++d) {
            if (!r.read_pod(&ti.ne[d], "tensor dim", &e)) return fail(e);
            if (ti.ne[d] == 0 || ti.ne[d] > kInt64Max) {
                return fail("tensor '" + ti.name + "' has invalid dim[" + u64s(d) + "] = " + u64s(ti.ne[d]));
            }
            if (!checked_mul_u64(n_elems, ti.ne[d], &n_elems) || n_elems > kInt64Max) {
                return fail("tensor '" + ti.name + "' element count overflows");
            }
        }
        ti.n_elems = n_elems;
        uint32_t type_raw = 0;
        if (!r.read_pod(&type_raw, "tensor type", &e)) return fail(e);
        const GGMLTypeTraits* tr = ggml_type_traits(type_raw);
        if (!tr) return fail("tensor '" + ti.name + "' has unsupported ggml type " + u64s(type_raw));
        ti.type = static_cast<GGMLType>(type_raw);
        if (ti.ne[0] % tr->block_size != 0) {
            return fail("tensor '" + ti.name + "' row length " + u64s(ti.ne[0]) + " is not a multiple of " +
                        tr->name + " block size " + u64s(tr->block_size));
        }
        uint64_t row_bytes = 0, nbytes = 0;
        if (!ggml_row_bytes(ti.type, ti.ne[0], &row_bytes) || !checked_mul_u64(row_bytes, n_elems / ti.ne[0], &nbytes)) {
            return fail("tensor '" + ti.name + "' byte size overflows");
        }
        ti.nbytes = nbytes;
        if (!r.read_pod(&ti.rel_offset, "tensor offset", &e)) return fail(e);
        if (ti.rel_offset % out->alignment != 0) {
            return fail("tensor '" + ti.name + "' offset " + u64s(ti.rel_offset) + " is not aligned to " +
                        u64s(out->alignment));
        }
        out->tensors.push_back(std::move(ti));
    }

    out->header_end = r.pos();
    uint64_t padded = 0;
    if (!checked_add_u64(out->header_end, out->alignment - 1, &padded)) return fail("data offset overflows");
    out->data_offset = padded - (padded % out->alignment);
    if (!out->tensors.empty() && out->data_offset > out->file_size) {
        return fail("data section offset " + u64s(out->data_offset) + " is past end of file " + u64s(out->file_size));
    }

    for (auto& ti : out->tensors) {
        uint64_t end = 0;
        if (!checked_add_u64(out->data_offset, ti.rel_offset, &ti.abs_offset) ||
            !checked_add_u64(ti.abs_offset, ti.nbytes, &end)) {
            return fail("tensor '" + ti.name + "' offset overflows");
        }
        if (end > out->file_size) {
            return fail("tensor '" + ti.name + "' data [" + u64s(ti.abs_offset) + ", " + u64s(end) +
                        ") exceeds file size " + u64s(out->file_size));
        }
    }
    // Tensor data ranges must not overlap.
    std::vector<const GGUFTensorInfo*> order;
    order.reserve(out->tensors.size());
    for (const auto& ti : out->tensors) order.push_back(&ti);
    std::sort(order.begin(), order.end(),
              [](const GGUFTensorInfo* a, const GGUFTensorInfo* b) { return a->rel_offset < b->rel_offset; });
    for (size_t k = 1; k < order.size(); ++k) {
        if (order[k - 1]->rel_offset + order[k - 1]->nbytes > order[k]->rel_offset) {
            return fail("tensor '" + order[k - 1]->name + "' overlaps tensor '" + order[k]->name + "'");
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Split naming
// ---------------------------------------------------------------------------
bool gguf_split_name_parse(const std::string& path, std::string* prefix, uint32_t* index, uint32_t* count) {
    // "-NNNNN-of-NNNNN.gguf" is 20 characters.
    static const char kSuffix[] = ".gguf";
    constexpr size_t kTail = 1 + 5 + 4 + 5 + 5;
    if (path.size() <= kTail) return false;
    const size_t base = path.size() - kTail;
    const char* s = path.c_str() + base;
    if (s[0] != '-' || std::memcmp(s + 6, "-of-", 4) != 0 || std::memcmp(s + 15, kSuffix, 5) != 0) return false;
    uint32_t a = 0, b = 0;
    for (int k = 0; k < 5; ++k) {
        const char ca = s[1 + k], cb = s[10 + k];
        if (ca < '0' || ca > '9' || cb < '0' || cb > '9') return false;
        a = a * 10 + static_cast<uint32_t>(ca - '0');
        b = b * 10 + static_cast<uint32_t>(cb - '0');
    }
    if (prefix) *prefix = path.substr(0, base);
    if (index) *index = a;
    if (count) *count = b;
    return true;
}

std::string gguf_split_name(const std::string& prefix, uint32_t index, uint32_t count) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "-%05u-of-%05u.gguf", index, count);
    return prefix + buf;
}

// ---------------------------------------------------------------------------
// GGUFModel
// ---------------------------------------------------------------------------
namespace {

bool shard_split_u64(const GGUFShard& sh, const char* key, uint64_t* out, bool* present, std::string* err) {
    const GGUFValue* v = sh.find(key);
    *present = v != nullptr;
    if (!v) return true;
    if (!scalar_as_u64(*v, out)) {
        set_err(err, sh.path + ": " + key + " must be a non-negative integer");
        return false;
    }
    return true;
}

}  // namespace

bool GGUFModel::open(const std::string& path, std::string* err, const GGUFLimits& limits) {
    shards_.clear();
    tensors_.clear();
    tensor_index_.clear();
    kv_index_.clear();

    std::string prefix;
    uint32_t idx = 0, count = 0;
    std::vector<std::string> paths;
    const bool split_name = gguf_split_name_parse(path, &prefix, &idx, &count);
    if (split_name && count >= 2) {
        if (idx != 1) {
            set_err(err, path + ": split GGUF must be opened through shard 00001 (got shard " + u64s(idx) + ")");
            return false;
        }
        for (uint32_t k = 1; k <= count; ++k) paths.push_back(gguf_split_name(prefix, k, count));
    } else {
        if (split_name && (idx != 1 || count != 1)) {
            set_err(err, path + ": invalid split shard name (index " + u64s(idx) + " of " + u64s(count) + ")");
            return false;
        }
        paths.push_back(path);
    }

    for (size_t k = 0; k < paths.size(); ++k) {
        GGUFShard sh;
        if (!gguf_parse_shard(paths[k], &sh, err, limits)) return false;
        uint64_t sc = 0, sn = 0;
        bool has_sc = false, has_sn = false;
        if (!shard_split_u64(sh, "split.count", &sc, &has_sc, err)) return false;
        if (!shard_split_u64(sh, "split.no", &sn, &has_sn, err)) return false;
        if (paths.size() == 1) {
            if (has_sc && sc > 1) {
                set_err(err, paths[k] + ": file declares split.count=" + u64s(sc) +
                                 " but is not named <prefix>-00001-of-NNNNN.gguf");
                return false;
            }
        } else {
            if (!has_sc || !has_sn) {
                set_err(err, paths[k] + ": split shard is missing split.count / split.no metadata");
                return false;
            }
            if (sc != paths.size() || sn != k) {
                set_err(err, paths[k] + ": split metadata (split.no=" + u64s(sn) + ", split.count=" + u64s(sc) +
                                 ") does not match shard " + u64s(k + 1) + " of " + u64s(paths.size()));
                return false;
            }
        }
        for (auto& ti : sh.tensors) {
            ti.shard_index = static_cast<uint32_t>(k);
            if (tensor_index_.count(ti.name)) {
                set_err(err, paths[k] + ": duplicate tensor name '" + ti.name + "' across shards");
                return false;
            }
            tensor_index_.emplace(ti.name, tensors_.size());
            tensors_.push_back(ti);
        }
        shards_.push_back(std::move(sh));
    }

    if (paths.size() > 1) {
        uint64_t total = 0;
        bool has_total = false;
        if (!shard_split_u64(shards_.front(), "split.tensors.count", &total, &has_total, err)) return false;
        if (has_total && total != tensors_.size()) {
            set_err(err, path + ": split.tensors.count=" + u64s(total) + " but shards contain " +
                             u64s(tensors_.size()) + " tensors");
            return false;
        }
    }
    for (size_t k = 0; k < shards_.front().kv.size(); ++k) kv_index_.emplace(shards_.front().kv[k].key, k);
    return true;
}

const GGUFValue* GGUFModel::find_kv(const std::string& key) const {
    auto it = kv_index_.find(key);
    return it == kv_index_.end() ? nullptr : &shards_.front().kv[it->second].value;
}

const GGUFTensorInfo* GGUFModel::find_tensor(const std::string& name) const {
    auto it = tensor_index_.find(name);
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

namespace {

// Common lookup preamble: handles missing keys per required/present semantics.
const GGUFValue* lookup(const GGUFModel& m, const std::string& key, bool required, bool* present, std::string* err,
                        bool* ok) {
    const GGUFValue* v = m.find_kv(key);
    if (present) *present = v != nullptr;
    *ok = true;
    if (!v && required) {
        set_err(err, "missing required GGUF key '" + key + "'");
        *ok = false;
    }
    return v;
}

}  // namespace

bool GGUFModel::get_u64(const std::string& key, uint64_t* out, bool required, bool* present, std::string* err) const {
    bool ok = false;
    const GGUFValue* v = lookup(*this, key, required, present, err, &ok);
    if (!v) return ok;
    if (!scalar_as_u64(*v, out)) {
        set_err(err, "GGUF key '" + key + "' is not a non-negative integer scalar");
        return false;
    }
    return true;
}

bool GGUFModel::get_u32(const std::string& key, uint32_t* out, bool required, bool* present, std::string* err) const {
    uint64_t v = 0;
    bool p = false;
    if (!get_u64(key, &v, required, &p, err)) return false;
    if (present) *present = p;
    if (!p) return true;
    if (v > 0xFFFFFFFFull) {
        set_err(err, "GGUF key '" + key + "' value " + u64s(v) + " does not fit in uint32");
        return false;
    }
    *out = static_cast<uint32_t>(v);
    return true;
}

bool GGUFModel::get_i64(const std::string& key, int64_t* out, bool required, bool* present, std::string* err) const {
    bool ok = false;
    const GGUFValue* v = lookup(*this, key, required, present, err, &ok);
    if (!v) return ok;
    if (!scalar_as_i64(*v, out)) {
        set_err(err, "GGUF key '" + key + "' is not an int64-representable integer scalar");
        return false;
    }
    return true;
}

bool GGUFModel::get_f64(const std::string& key, double* out, bool required, bool* present, std::string* err) const {
    bool ok = false;
    const GGUFValue* v = lookup(*this, key, required, present, err, &ok);
    if (!v) return ok;
    if (gguf_type_is_float(v->type)) {
        *out = v->f64;
        return true;
    }
    int64_t i = 0;
    if (scalar_as_i64(*v, &i)) {
        *out = static_cast<double>(i);
        return true;
    }
    set_err(err, "GGUF key '" + key + "' is not a numeric scalar");
    return false;
}

bool GGUFModel::get_str(const std::string& key, std::string* out, bool required, bool* present, std::string* err) const {
    bool ok = false;
    const GGUFValue* v = lookup(*this, key, required, present, err, &ok);
    if (!v) return ok;
    if (v->type != GGUFValueType::STRING) {
        set_err(err, "GGUF key '" + key + "' is not a string");
        return false;
    }
    *out = v->str;
    return true;
}

bool GGUFModel::get_u64_array_bits(const std::string& key, std::vector<uint64_t>* out, bool required, bool* present,
                                   std::string* err) const {
    bool ok = false;
    const GGUFValue* v = lookup(*this, key, required, present, err, &ok);
    if (!v) return ok;
    out->clear();
    if (!v->is_array()) {
        uint64_t u = 0;
        int64_t i = 0;
        if (v->type != GGUFValueType::BOOL && gguf_type_is_unsigned(v->type)) {
            u = v->u64;
        } else if (gguf_type_is_signed(v->type)) {
            i = v->i64;
            u = static_cast<uint64_t>(i);
        } else {
            set_err(err, "GGUF key '" + key + "' is not an integer scalar/array");
            return false;
        }
        out->push_back(u);
        return true;
    }
    if (v->arr_type == GGUFValueType::BOOL) {
        set_err(err, "GGUF key '" + key + "' is a bool array, expected integers");
        return false;
    }
    if (gguf_type_is_unsigned(v->arr_type)) {
        *out = v->arr_u;
        return true;
    }
    if (gguf_type_is_signed(v->arr_type)) {
        out->reserve(v->arr_i.size());
        for (int64_t i : v->arr_i) out->push_back(static_cast<uint64_t>(i));
        return true;
    }
    set_err(err, "GGUF key '" + key + "' is not an integer array");
    return false;
}

bool GGUFModel::get_u32_array(const std::string& key, std::vector<uint32_t>* out, bool required, bool* present,
                              std::string* err) const {
    bool ok = false;
    const GGUFValue* v = lookup(*this, key, required, present, err, &ok);
    if (!v) return ok;
    out->clear();
    auto push_checked = [&](uint64_t u) {
        if (u > 0xFFFFFFFFull) {
            set_err(err, "GGUF key '" + key + "' element " + u64s(u) + " does not fit in uint32");
            return false;
        }
        out->push_back(static_cast<uint32_t>(u));
        return true;
    };
    if (!v->is_array()) {
        uint64_t u = 0;
        if (!scalar_as_u64(*v, &u)) {
            set_err(err, "GGUF key '" + key + "' is not a non-negative integer");
            return false;
        }
        return push_checked(u);
    }
    if (gguf_type_is_unsigned(v->arr_type)) {
        for (uint64_t u : v->arr_u) {
            if (!push_checked(u)) return false;
        }
        return true;
    }
    if (gguf_type_is_signed(v->arr_type)) {
        for (int64_t i : v->arr_i) {
            if (i < 0) {
                set_err(err, "GGUF key '" + key + "' has negative element " + std::to_string(i));
                return false;
            }
            if (!push_checked(static_cast<uint64_t>(i))) return false;
        }
        return true;
    }
    set_err(err, "GGUF key '" + key + "' is not an integer array");
    return false;
}

bool GGUFModel::get_i64_array(const std::string& key, std::vector<int64_t>* out, bool required, bool* present,
                              std::string* err) const {
    bool ok = false;
    const GGUFValue* v = lookup(*this, key, required, present, err, &ok);
    if (!v) return ok;
    if (!v->is_array() || v->arr_type == GGUFValueType::STRING || gguf_type_is_float(v->arr_type)) {
        set_err(err, "GGUF key '" + key + "' is not an integer array");
        return false;
    }
    out->clear();
    if (gguf_type_is_signed(v->arr_type)) {
        *out = v->arr_i;
        return true;
    }
    for (uint64_t u : v->arr_u) {
        if (u > kInt64Max) {
            set_err(err, "GGUF key '" + key + "' element does not fit in int64");
            return false;
        }
        out->push_back(static_cast<int64_t>(u));
    }
    return true;
}

bool GGUFModel::get_f64_array(const std::string& key, std::vector<double>* out, bool required, bool* present,
                              std::string* err) const {
    bool ok = false;
    const GGUFValue* v = lookup(*this, key, required, present, err, &ok);
    if (!v) return ok;
    if (!v->is_array() || !gguf_type_is_float(v->arr_type)) {
        set_err(err, "GGUF key '" + key + "' is not a float array");
        return false;
    }
    *out = v->arr_f;
    return true;
}

bool GGUFModel::get_str_array(const std::string& key, const std::vector<std::string>** out, bool required,
                              bool* present, std::string* err) const {
    bool ok = false;
    const GGUFValue* v = lookup(*this, key, required, present, err, &ok);
    if (!v) return ok;
    if (!v->is_array() || v->arr_type != GGUFValueType::STRING) {
        set_err(err, "GGUF key '" + key + "' is not a string array");
        return false;
    }
    *out = &v->arr_str;
    return true;
}

bool GGUFModel::get_u32_or_arr(const std::string& key, uint32_t n_layer, std::vector<uint32_t>* out, bool required,
                               bool* present, std::string* err) const {
    const GGUFValue* v = find_kv(key);
    if (!get_u32_array(key, out, required, present, err)) return false;
    if (!v) return true;
    if (!v->is_array()) {
        const uint32_t scalar = out->front();  // copy: assign() must not alias its own element
        out->assign(n_layer, scalar);
        return true;
    }
    if (out->size() != n_layer) {
        set_err(err, "GGUF key '" + key + "' per-layer array has " + u64s(out->size()) + " entries, expected " +
                         u64s(n_layer));
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// qwen4exp hparams
// ---------------------------------------------------------------------------
const uint64_t* Qwen4HParams::ple_mult_for(size_t slot) const {
    const size_t stride = ple_ngram_size;
    if (stride == 0 || slot >= ple_layers.size()) return nullptr;
    if (ple_multipliers.size() == stride) return ple_multipliers.data();
    if (ple_multipliers.size() == stride * ple_layers.size()) return ple_multipliers.data() + slot * stride;
    return nullptr;
}

const uint64_t* Qwen4HParams::ple_offsets_for(size_t slot) const {
    const size_t stride = ple_n_heads;
    if (stride == 0 || slot >= ple_layers.size()) return nullptr;
    if (ple_head_offsets.size() == stride) return ple_head_offsets.data();
    if (ple_head_offsets.size() == stride * ple_layers.size()) return ple_head_offsets.data() + slot * stride;
    return nullptr;
}

const uint64_t* Qwen4HParams::ple_vocab_for(size_t slot) const {
    const size_t stride = ple_n_heads;
    if (stride == 0 || slot >= ple_layers.size()) return nullptr;
    if (ple_head_vocab_sizes.size() == stride) return ple_head_vocab_sizes.data();
    if (ple_head_vocab_sizes.size() == stride * ple_layers.size()) return ple_head_vocab_sizes.data() + slot * stride;
    return nullptr;
}

bool load_qwen4_hparams(const GGUFModel& m, Qwen4HParams* hp, std::string* err) {
    *hp = Qwen4HParams();
    if (!m.get_str("general.architecture", &hp->arch, true, nullptr, err)) return false;
    if (hp->arch != "qwen4exp") {
        set_err(err, "unsupported architecture '" + hp->arch + "' (expected qwen4exp)");
        return false;
    }
    const std::string p = hp->arch + ".";
    auto req_u32 = [&](const char* k, uint32_t* out) { return m.get_u32(p + k, out, true, nullptr, err); };
    auto opt_u32 = [&](const char* k, uint32_t* out) { return m.get_u32(p + k, out, false, nullptr, err); };
    auto nonzero = [&](const char* k, uint64_t v) {
        if (v == 0) {
            set_err(err, "qwen4exp hparam '" + p + k + "' must be non-zero");
            return false;
        }
        return true;
    };

    if (!req_u32("block_count", &hp->n_layer) || !nonzero("block_count", hp->n_layer)) return false;
    // W1: per-layer arrays are sized by block_count; cap it so hostile
    // metadata cannot trigger multi-GB allocations.
    if (hp->n_layer > kMaxBlockCount) {
        set_err(err, "qwen4exp block_count " + u64s(hp->n_layer) + " exceeds the limit " + u64s(kMaxBlockCount));
        return false;
    }
    if (!req_u32("embedding_length", &hp->n_embd) || !nonzero("embedding_length", hp->n_embd)) return false;
    if (!m.get_u32_or_arr(p + "attention.head_count", hp->n_layer, &hp->n_head, true, nullptr, err)) return false;
    if (!m.get_u32_or_arr(p + "attention.head_count_kv", hp->n_layer, &hp->n_head_kv, true, nullptr, err)) return false;
    if (!req_u32("attention.key_length", &hp->head_dim_k) || !nonzero("attention.key_length", hp->head_dim_k)) return false;
    if (!req_u32("attention.value_length", &hp->head_dim_v) || !nonzero("attention.value_length", hp->head_dim_v)) return false;

    double eps = 0, freq = 0;
    if (!m.get_f64(p + "attention.layer_norm_rms_epsilon", &eps, true, nullptr, err)) return false;
    if (!(eps > 0.0) || !std::isfinite(eps)) {
        set_err(err, "qwen4exp rms epsilon must be finite and > 0");
        return false;
    }
    hp->rms_eps = static_cast<float>(eps);
    if (!m.get_f64(p + "rope.freq_base", &freq, true, nullptr, err)) return false;
    if (!(freq > 0.0) || !std::isfinite(freq)) {
        set_err(err, "qwen4exp rope.freq_base must be finite and > 0");
        return false;
    }
    hp->rope_freq_base = static_cast<float>(freq);
    if (!req_u32("rope.dimension_count", &hp->rope_dim) || !nonzero("rope.dimension_count", hp->rope_dim)) return false;
    if (!m.get_u32_array(p + "rope.dimension_sections", &hp->rope_sections, false, nullptr, err)) return false;

    if (!req_u32("expert_count", &hp->n_expert) || !nonzero("expert_count", hp->n_expert)) return false;
    if (!req_u32("expert_used_count", &hp->n_expert_used) || !nonzero("expert_used_count", hp->n_expert_used)) return false;
    if (hp->n_expert_used > hp->n_expert) {
        set_err(err, "qwen4exp expert_used_count exceeds expert_count");
        return false;
    }
    if (!m.get_u32_or_arr(p + "expert_feed_forward_length", hp->n_layer, &hp->n_ff_exp, true, nullptr, err)) return false;
    for (uint32_t v : hp->n_ff_exp) {
        if (!nonzero("expert_feed_forward_length", v)) return false;
    }
    if (!opt_u32("expert_shared_feed_forward_length", &hp->n_ff_shexp)) return false;

    if (!req_u32("ssm.conv_kernel", &hp->ssm_d_conv) || !nonzero("ssm.conv_kernel", hp->ssm_d_conv)) return false;
    if (!req_u32("ssm.inner_size", &hp->ssm_d_inner) || !nonzero("ssm.inner_size", hp->ssm_d_inner)) return false;
    if (!req_u32("ssm.state_size", &hp->ssm_d_state) || !nonzero("ssm.state_size", hp->ssm_d_state)) return false;
    if (!req_u32("ssm.time_step_rank", &hp->ssm_dt_rank) || !nonzero("ssm.time_step_rank", hp->ssm_dt_rank)) return false;
    if (!req_u32("ssm.group_count", &hp->ssm_n_group) || !nonzero("ssm.group_count", hp->ssm_n_group)) return false;

    if (!req_u32("hyper_connection.count", &hp->hc_count)) return false;
    if (hp->hc_count <= 1) {
        set_err(err, "qwen4exp hyper_connection.count must be > 1 (got " + u64s(hp->hc_count) + ")");
        return false;
    }
    if (!req_u32("hyper_connection.low_rank", &hp->hc_lowrank) || !nonzero("hyper_connection.low_rank", hp->hc_lowrank)) return false;

    if (!opt_u32("attention.indexer.head_count", &hp->indexer_n_head)) return false;
    if (!opt_u32("attention.indexer.key_length", &hp->indexer_head_dim)) return false;
    if (!opt_u32("attention.indexer.top_k", &hp->indexer_top_k)) return false;
    if (!m.get_u32_array(p + "attention.compress_ratios", &hp->compress_ratios, false, nullptr, err)) return false;

    // Trailing MTP layers (optional; 0 when absent).
    if (!opt_u32("nextn_predict_layers", &hp->nextn_predict_layers)) return false;
    if (hp->nextn_predict_layers >= hp->n_layer) {
        set_err(err, "qwen4exp nextn_predict_layers " + u64s(hp->nextn_predict_layers) + " must be < block_count " +
                         u64s(hp->n_layer));
        return false;
    }

    // Layer schedule.
    bool has_interval = false, has_recr = false;
    if (!m.get_u32(p + "full_attention_interval", &hp->full_attention_interval, false, &has_interval, err)) return false;
    if (has_interval && !nonzero("full_attention_interval", hp->full_attention_interval)) return false;
    const GGUFValue* rv = m.find_kv(p + "attention.recurrent_layers");
    has_recr = rv != nullptr;
    if (!has_interval && !has_recr) {
        set_err(err, "qwen4exp needs full_attention_interval or attention.recurrent_layers");
        return false;
    }
    std::vector<uint8_t> from_interval;
    if (has_interval) {
        // The interval schedules the base layers only; trailing MTP layers
        // (il >= base_layers()) are full attention.
        from_interval.assign(hp->n_layer, 0);
        for (uint32_t il = 0; il < hp->base_layers(); ++il) {
            from_interval[il] = ((il + 1) % hp->full_attention_interval) != 0 ? 1 : 0;
        }
    }
    if (has_recr) {
        std::vector<uint8_t> flags(hp->n_layer, 0);
        if (rv->is_array() && rv->arr_type == GGUFValueType::BOOL) {
            if (rv->arr_u.size() != hp->n_layer) {
                set_err(err, "qwen4exp attention.recurrent_layers bool array length mismatch");
                return false;
            }
            for (uint32_t il = 0; il < hp->n_layer; ++il) flags[il] = rv->arr_u[il] ? 1 : 0;
        } else {
            std::vector<uint32_t> vals;
            if (!m.get_u32_array(p + "attention.recurrent_layers", &vals, true, nullptr, err)) return false;
            const bool all01 = std::all_of(vals.begin(), vals.end(), [](uint32_t x) { return x <= 1; });
            if (vals.size() == hp->n_layer && all01) {
                for (uint32_t il = 0; il < hp->n_layer; ++il) flags[il] = static_cast<uint8_t>(vals[il]);
            } else {
                for (uint32_t il : vals) {
                    if (il >= hp->n_layer || flags[il]) {
                        set_err(err, "qwen4exp attention.recurrent_layers has invalid/duplicate layer id " + u64s(il));
                        return false;
                    }
                    flags[il] = 1;
                }
            }
        }
        if (has_interval && flags != from_interval) {
            set_err(err, "qwen4exp attention.recurrent_layers disagrees with full_attention_interval");
            return false;
        }
        hp->recurrent = std::move(flags);
    } else {
        hp->recurrent = std::move(from_interval);
    }
    for (uint32_t il = 0; il < hp->n_layer; ++il) {
        if (hp->recurrent[il]) continue;
        const uint32_t nh = hp->n_head[il], nkv = hp->n_head_kv[il];
        if (nh == 0 || nkv == 0 || nh % nkv != 0) {
            set_err(err, "qwen4exp attention layer " + u64s(il) + " has invalid head_count " + u64s(nh) +
                             " / head_count_kv " + u64s(nkv));
            return false;
        }
    }

    // PLE / Engram.
    if (!m.get_u32_array(p + "ple.layers", &hp->ple_layers, true, nullptr, err)) return false;
    if (hp->ple_layers.empty()) {
        set_err(err, "qwen4exp ple.layers is empty");
        return false;
    }
    for (size_t k = 0; k < hp->ple_layers.size(); ++k) {
        if (hp->ple_layers[k] >= hp->n_layer) {
            set_err(err, "qwen4exp ple.layers entry " + u64s(hp->ple_layers[k]) + " >= block_count");
            return false;
        }
        if (hp->ple_layers[k] >= hp->base_layers()) {
            set_err(err, "qwen4exp ple.layers entry " + u64s(hp->ple_layers[k]) + " is a trailing MTP layer (>= " +
                             u64s(hp->base_layers()) + " base layers)");
            return false;
        }
        for (size_t j = 0; j < k; ++j) {
            if (hp->ple_layers[j] == hp->ple_layers[k]) {
                set_err(err, "qwen4exp ple.layers has duplicate layer " + u64s(hp->ple_layers[k]));
                return false;
            }
        }
    }
    if (!req_u32("ple.ngram_size", &hp->ple_ngram_size)) return false;
    if (hp->ple_ngram_size < 2 || hp->ple_ngram_size > 64) {
        set_err(err, "qwen4exp ple.ngram_size must be in [2, 64]");
        return false;
    }
    if (!req_u32("ple.heads_per_ngram", &hp->ple_heads_per_ngram) || !nonzero("ple.heads_per_ngram", hp->ple_heads_per_ngram)) return false;
    if (!req_u32("ple.conv_kernel", &hp->ple_conv_kernel) || !nonzero("ple.conv_kernel", hp->ple_conv_kernel)) return false;
    uint64_t nh64 = 0, hist64 = 0;
    if (!checked_mul_u64(hp->ple_ngram_size - 1, hp->ple_heads_per_ngram, &nh64) || nh64 > (1u << 20) ||
        !checked_mul_u64(hp->ple_conv_kernel - 1, hp->ple_ngram_size, &hist64) || hist64 > (1u << 20)) {
        set_err(err, "qwen4exp PLE head/history count too large");
        return false;
    }
    hp->ple_n_heads = static_cast<uint32_t>(nh64);
    hp->ple_dilation = hp->ple_ngram_size;
    hp->ple_hist = static_cast<uint32_t>(hist64);

    int64_t eos = 0, img = -1;
    if (!m.get_i64(p + "ple.eos_token_id", &eos, true, nullptr, err)) return false;
    if (eos < 0 || eos > std::numeric_limits<int32_t>::max()) {
        set_err(err, "qwen4exp ple.eos_token_id out of range");
        return false;
    }
    hp->ple_eos_token_id = static_cast<int32_t>(eos);
    bool has_img = false;
    if (!m.get_i64(p + "ple.image_token_id", &img, false, &has_img, err)) return false;
    if (has_img) {
        if (img < 0 || img > std::numeric_limits<int32_t>::max()) {
            set_err(err, "qwen4exp ple.image_token_id out of range");
            return false;
        }
        hp->ple_image_token_id = static_cast<int32_t>(img);
    }
    bool has_ple_len = false;
    if (!m.get_u32(p + "embedding_length_per_layer_input", &hp->n_embd_per_layer, false, &has_ple_len, err)) {
        return false;
    }
    if (!has_ple_len) {
        if (!opt_u32("embedding_length_per_layer", &hp->n_embd_per_layer)) return false;
    }

    if (!m.get_u64_array_bits(p + "ple.layer_multipliers", &hp->ple_multipliers, true, nullptr, err)) return false;
    if (!m.get_u64_array_bits(p + "ple.head_offsets", &hp->ple_head_offsets, true, nullptr, err)) return false;
    if (!m.get_u64_array_bits(p + "ple.head_vocab_sizes", &hp->ple_head_vocab_sizes, true, nullptr, err)) return false;
    auto check_neg = [&](const char* k) {
        // Offsets / vocab sizes are counts: signed negatives are invalid.
        const GGUFValue* v = m.find_kv(p + k);
        if (v && v->is_array() && gguf_type_is_signed(v->arr_type)) {
            for (int64_t x : v->arr_i) {
                if (x < 0) {
                    set_err(err, "qwen4exp " + p + k + " has a negative entry");
                    return false;
                }
            }
        }
        if (v && !v->is_array() && gguf_type_is_signed(v->type) && v->i64 < 0) {
            set_err(err, "qwen4exp " + p + k + " is negative");
            return false;
        }
        return true;
    };
    if (!check_neg("ple.head_offsets") || !check_neg("ple.head_vocab_sizes")) return false;
    const size_t n_pl = hp->ple_layers.size();
    auto len_ok = [&](size_t len, size_t stride) { return len == stride || len == stride * n_pl; };
    if (!len_ok(hp->ple_multipliers.size(), hp->ple_ngram_size)) {
        set_err(err, "qwen4exp ple.layer_multipliers has " + u64s(hp->ple_multipliers.size()) +
                         " entries, expected ngram_size (" + u64s(hp->ple_ngram_size) + ") or ngram_size * n_ple_layers");
        return false;
    }
    if (!len_ok(hp->ple_head_offsets.size(), hp->ple_n_heads) || !len_ok(hp->ple_head_vocab_sizes.size(), hp->ple_n_heads)) {
        set_err(err, "qwen4exp ple.head_offsets / ple.head_vocab_sizes must have (ngram_size-1)*heads_per_ngram = " +
                         u64s(hp->ple_n_heads) + " entries (or that times n_ple_layers)");
        return false;
    }
    // W2: validate every (offset, vocab) slot either array can supply. The
    // two arrays may differ in length (one shared set vs one set per PLE
    // layer), so walk max(len) entries with each array wrapping at its own
    // length -- exactly the pairs ple_offsets_for / ple_vocab_for can serve.
    const size_t n_off = hp->ple_head_offsets.size(), n_voc = hp->ple_head_vocab_sizes.size();
    for (size_t k = 0; k < std::max(n_off, n_voc); ++k) {
        uint64_t end = 0;
        const uint64_t voc = hp->ple_head_vocab_sizes[k % n_voc];
        const uint64_t off = hp->ple_head_offsets[k % n_off];
        if (voc == 0) {
            set_err(err, "qwen4exp ple.head_vocab_sizes has a zero entry");
            return false;
        }
        if (!checked_add_u64(off, voc, &end) || end > 0xFFFFFFFFull) {
            set_err(err, "qwen4exp PLE head row range (offset " + u64s(off) + " + vocab " + u64s(voc) +
                             ") exceeds uint32 row ids");
            return false;
        }
    }

    // Vocabulary size (informational, used by the tokenizer/inspect).
    const GGUFValue* toks = m.find_kv("tokenizer.ggml.tokens");
    if (toks && toks->is_array()) {
        if (toks->array_size() > 0xFFFFFFFFull) {
            set_err(err, "tokenizer vocabulary too large");
            return false;
        }
        hp->n_vocab = static_cast<uint32_t>(toks->array_size());
    } else if (const GGUFTensorInfo* te = m.find_tensor("token_embd.weight")) {
        if (te->n_dims >= 2 && te->ne[1] <= 0xFFFFFFFFull) hp->n_vocab = static_cast<uint32_t>(te->ne[1]);
    }
    return true;
}

}  // namespace q4m
