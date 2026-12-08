#include "json.hpp"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <unordered_set>

namespace q4m::json {

// ---------------------------------------------------------------------------
// Value
// ---------------------------------------------------------------------------
namespace {

const Value::Array kEmptyArray;
const Value::Object kEmptyObject;

std::string format_double(double d) {
    if (!std::isfinite(d)) return "null";
    if (d == 0.0) return std::signbit(d) ? "-0" : "0";
    if (std::fabs(d) < 9007199254740992.0 && d == std::trunc(d)) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.0f", d);
        return buf;
    }
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%.17g", d);
    return buf;
}

}  // namespace

Value::Value(double d) : type_(Type::Number), num_(d), str_(format_double(d)) {}
Value::Value(int64_t v) : type_(Type::Number), num_(static_cast<double>(v)), str_(std::to_string(v)) {}
Value::Value(uint64_t v) : type_(Type::Number), num_(static_cast<double>(v)), str_(std::to_string(v)) {}

Value Value::number_lexeme(double d, std::string lexeme) {
    Value v;
    v.type_ = Type::Number;
    v.num_ = d;
    v.str_ = std::move(lexeme);
    return v;
}

bool Value::as_u64(uint64_t* out) const {
    if (type_ != Type::Number || str_.empty()) return false;
    uint64_t v = 0;
    for (char c : str_) {
        if (c < '0' || c > '9') return false;  // sign, fraction or exponent
        const uint64_t d = static_cast<uint64_t>(c - '0');
        if (v > (std::numeric_limits<uint64_t>::max() - d) / 10) return false;
        v = v * 10 + d;
    }
    *out = v;
    return true;
}

bool Value::as_i64(int64_t* out) const {
    if (type_ != Type::Number || str_.empty()) return false;
    const bool neg = str_[0] == '-';
    uint64_t mag = 0;
    const Value tmp = Value::number_lexeme(0.0, neg ? str_.substr(1) : str_);
    if (!tmp.as_u64(&mag)) return false;
    if (neg) {
        if (mag > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1) return false;
        *out = mag == static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1
                   ? std::numeric_limits<int64_t>::min()
                   : -static_cast<int64_t>(mag);
    } else {
        if (mag > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return false;
        *out = static_cast<int64_t>(mag);
    }
    return true;
}

const Value::Array& Value::as_array() const { return type_ == Type::Array && arr_ ? *arr_ : kEmptyArray; }
const Value::Object& Value::as_object() const { return type_ == Type::Object && obj_ ? *obj_ : kEmptyObject; }

size_t Value::size() const {
    if (type_ == Type::Array) return as_array().size();
    if (type_ == Type::Object) return as_object().size();
    return 0;
}

const Value* Value::find(std::string_view key) const {
    if (type_ != Type::Object) return nullptr;
    for (const auto& kv : as_object()) {
        if (kv.first == key) return &kv.second;
    }
    return nullptr;
}

// Copy-on-write: copies of a Value share containers until one is mutated.
Value::Array& Value::arr_mut() {
    if (type_ != Type::Array) {
        *this = Value::array();
    } else if (!arr_) {
        arr_ = std::make_shared<Array>();
    } else if (arr_.use_count() > 1) {
        arr_ = std::make_shared<Array>(*arr_);
    }
    return *arr_;
}

Value::Object& Value::obj_mut() {
    if (type_ != Type::Object) {
        *this = Value::object();
    } else if (!obj_) {
        obj_ = std::make_shared<Object>();
    } else if (obj_.use_count() > 1) {
        obj_ = std::make_shared<Object>(*obj_);
    }
    return *obj_;
}

Value& Value::set(std::string_view key, Value v) {
    Object& o = obj_mut();
    for (auto& kv : o) {
        if (kv.first == key) {
            kv.second = std::move(v);
            return kv.second;
        }
    }
    o.emplace_back(std::string(key), std::move(v));
    return o.back().second;
}

Value& Value::push(Value v) {
    Array& a = arr_mut();
    a.push_back(std::move(v));
    return a.back();
}

// ---------------------------------------------------------------------------
// UTF-8 helpers
// ---------------------------------------------------------------------------
namespace {

// Length of the valid UTF-8 sequence starting at s[i] (1..4), or 0 when the
// bytes there are not a well-formed sequence (overlong, surrogate, > U+10FFFF,
// truncated or a stray continuation byte).
size_t utf8_valid_len(std::string_view s, size_t i) {
    const auto b = [&](size_t k) { return static_cast<unsigned char>(s[k]); };
    const unsigned char c = b(i);
    if (c < 0x80) return 1;
    size_t n = 0;
    unsigned char lo = 0x80, hi = 0xBF;
    if (c >= 0xC2 && c <= 0xDF) {
        n = 2;
    } else if (c >= 0xE0 && c <= 0xEF) {
        n = 3;
        if (c == 0xE0) lo = 0xA0;   // no overlongs
        if (c == 0xED) hi = 0x9F;   // no UTF-16 surrogates
    } else if (c >= 0xF0 && c <= 0xF4) {
        n = 4;
        if (c == 0xF0) lo = 0x90;   // no overlongs
        if (c == 0xF4) hi = 0x8F;   // <= U+10FFFF
    } else {
        return 0;
    }
    if (i + n > s.size()) return 0;
    if (b(i + 1) < lo || b(i + 1) > hi) return 0;
    for (size_t k = 2; k < n; ++k) {
        if (b(i + k) < 0x80 || b(i + k) > 0xBF) return 0;
    }
    return n;
}

void append_utf8(std::string* out, uint32_t cp) {
    if (cp < 0x80) {
        out->push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out->push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out->push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out->push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out->push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

// ---------------------------------------------------------------------------
// Parser
// ---------------------------------------------------------------------------
class Parser {
public:
    explicit Parser(std::string_view s) : s_(s) {}

    bool run(Value* out, std::string* err) {
        skip_ws();
        if (!value(out, 0)) return report(err);
        skip_ws();
        if (pos_ != s_.size()) {
            fail("trailing characters after the JSON value");
            return report(err);
        }
        return true;
    }

private:
    bool report(std::string* err) {
        if (err) *err = "json: " + msg_ + " at byte " + std::to_string(pos_);
        return false;
    }
    bool fail(const char* m) {
        if (msg_.empty()) msg_ = m;
        return false;
    }
    bool eof() const { return pos_ >= s_.size(); }
    char peek() const { return s_[pos_]; }

    void skip_ws() {
        while (!eof()) {
            const char c = peek();
            if (c != ' ' && c != '\t' && c != '\n' && c != '\r') break;
            ++pos_;
        }
    }

    bool literal(std::string_view word) {
        if (s_.substr(pos_, word.size()) != word) return fail("invalid literal");
        pos_ += word.size();
        return true;
    }

    bool value(Value* out, size_t depth) {
        if (eof()) return fail("unexpected end of input");
        switch (peek()) {
            case '{': return object(out, depth + 1);
            case '[': return array(out, depth + 1);
            case '"': {
                std::string s;
                if (!string(&s)) return false;
                *out = Value(std::move(s));
                return true;
            }
            case 't':
                if (!literal("true")) return false;
                *out = Value(true);
                return true;
            case 'f':
                if (!literal("false")) return false;
                *out = Value(false);
                return true;
            case 'n':
                if (!literal("null")) return false;
                *out = Value(nullptr);
                return true;
            default:
                if (peek() == '-' || (peek() >= '0' && peek() <= '9')) return number(out);
                return fail("unexpected character");
        }
    }

    bool object(Value* out, size_t depth) {
        if (depth > kMaxDepth) return fail("nesting depth exceeds 64");
        ++pos_;  // '{'
        Value::Object obj;
        std::unordered_set<std::string> keys;
        skip_ws();
        if (!eof() && peek() == '}') {
            ++pos_;
            *out = Value(std::move(obj));
            return true;
        }
        while (true) {
            skip_ws();
            if (eof() || peek() != '"') return fail("expected a string object key");
            std::string key;
            if (!string(&key)) return false;
            // Hash set keeps duplicate detection linear on hostile, wide objects.
            if (!keys.insert(key).second) return fail("duplicate object key");
            skip_ws();
            if (eof() || peek() != ':') return fail("expected ':' after object key");
            ++pos_;
            skip_ws();
            Value v;
            if (!value(&v, depth)) return false;
            obj.emplace_back(std::move(key), std::move(v));
            skip_ws();
            if (eof()) return fail("unterminated object");
            if (peek() == ',') {
                ++pos_;
                continue;
            }
            if (peek() == '}') {
                ++pos_;
                *out = Value(std::move(obj));
                return true;
            }
            return fail("expected ',' or '}' in object");
        }
    }

    bool array(Value* out, size_t depth) {
        if (depth > kMaxDepth) return fail("nesting depth exceeds 64");
        ++pos_;  // '['
        Value::Array arr;
        skip_ws();
        if (!eof() && peek() == ']') {
            ++pos_;
            *out = Value(std::move(arr));
            return true;
        }
        while (true) {
            skip_ws();
            Value v;
            if (!value(&v, depth)) return false;
            arr.push_back(std::move(v));
            skip_ws();
            if (eof()) return fail("unterminated array");
            if (peek() == ',') {
                ++pos_;
                continue;
            }
            if (peek() == ']') {
                ++pos_;
                *out = Value(std::move(arr));
                return true;
            }
            return fail("expected ',' or ']' in array");
        }
    }

    bool hex4(uint32_t* out) {
        if (pos_ + 4 > s_.size()) return fail("truncated \\u escape");
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = s_[pos_ + static_cast<size_t>(k)];
            v <<= 4;
            if (c >= '0' && c <= '9') {
                v |= static_cast<uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                v |= static_cast<uint32_t>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                v |= static_cast<uint32_t>(c - 'A' + 10);
            } else {
                return fail("invalid hex digit in \\u escape");
            }
        }
        pos_ += 4;
        *out = v;
        return true;
    }

    bool string(std::string* out) {
        ++pos_;  // opening quote
        while (true) {
            if (eof()) return fail("unterminated string");
            const unsigned char c = static_cast<unsigned char>(peek());
            if (c == '"') {
                ++pos_;
                return true;
            }
            if (c < 0x20) return fail("unescaped control character in string");
            if (c == '\\') {
                ++pos_;
                if (eof()) return fail("unterminated escape");
                const char e = peek();
                ++pos_;
                switch (e) {
                    case '"': out->push_back('"'); break;
                    case '\\': out->push_back('\\'); break;
                    case '/': out->push_back('/'); break;
                    case 'b': out->push_back('\b'); break;
                    case 'f': out->push_back('\f'); break;
                    case 'n': out->push_back('\n'); break;
                    case 'r': out->push_back('\r'); break;
                    case 't': out->push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!hex4(&cp)) return false;
                        if (cp >= 0xDC00 && cp <= 0xDFFF) return fail("unpaired low surrogate in \\u escape");
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            if (pos_ + 2 > s_.size() || s_[pos_] != '\\' || s_[pos_ + 1] != 'u') {
                                return fail("unpaired high surrogate in \\u escape");
                            }
                            pos_ += 2;
                            uint32_t lo = 0;
                            if (!hex4(&lo)) return false;
                            if (lo < 0xDC00 || lo > 0xDFFF) return fail("invalid low surrogate in \\u escape");
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: return fail("invalid escape sequence");
                }
                continue;
            }
            const size_t n = utf8_valid_len(s_, pos_);
            if (n == 0) return fail("invalid UTF-8 in string");
            out->append(s_.data() + pos_, n);
            pos_ += n;
        }
    }

    bool number(Value* out) {
        const size_t start = pos_;
        auto digit = [&]() { return !eof() && peek() >= '0' && peek() <= '9'; };
        if (peek() == '-') ++pos_;
        if (!digit()) return fail("invalid number");
        if (peek() == '0') {
            ++pos_;
            if (digit()) return fail("leading zero in number");
        } else {
            while (digit()) ++pos_;
        }
        if (!eof() && peek() == '.') {
            ++pos_;
            if (!digit()) return fail("missing digits after decimal point");
            while (digit()) ++pos_;
        }
        if (!eof() && (peek() == 'e' || peek() == 'E')) {
            ++pos_;
            if (!eof() && (peek() == '+' || peek() == '-')) ++pos_;
            if (!digit()) return fail("missing exponent digits");
            while (digit()) ++pos_;
        }
        std::string lex(s_.substr(start, pos_ - start));
        errno = 0;
        char* end = nullptr;
        const double d = std::strtod(lex.c_str(), &end);
        if (!end || *end != '\0' || !std::isfinite(d)) return fail("number out of range");
        *out = Value::number_lexeme(d, std::move(lex));
        return true;
    }

    std::string_view s_;
    size_t pos_ = 0;
    std::string msg_;
};

}  // namespace

bool parse(std::string_view text, Value* out, std::string* err) {
    if (text.size() > kMaxInputBytes) {
        if (err) *err = "json: input of " + std::to_string(text.size()) + " bytes exceeds the 16 MiB limit";
        return false;
    }
    Value v;
    Parser p(text);
    if (!p.run(&v, err)) return false;
    *out = std::move(v);
    return true;
}

// ---------------------------------------------------------------------------
// Serializer
// ---------------------------------------------------------------------------
bool is_valid_utf8(std::string_view s) {
    for (size_t i = 0; i < s.size();) {
        const size_t n = utf8_valid_len(s, i);
        if (n == 0) return false;
        i += n;
    }
    return true;
}

void escape_string(std::string_view s, std::string* out) {
    static const char kHex[] = "0123456789abcdef";
    out->push_back('"');
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            switch (c) {
                case '"': *out += "\\\""; break;
                case '\\': *out += "\\\\"; break;
                case '\b': *out += "\\b"; break;
                case '\f': *out += "\\f"; break;
                case '\n': *out += "\\n"; break;
                case '\r': *out += "\\r"; break;
                case '\t': *out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        *out += "\\u00";
                        out->push_back(kHex[c >> 4]);
                        out->push_back(kHex[c & 0xF]);
                    } else {
                        out->push_back(static_cast<char>(c));
                    }
            }
            ++i;
            continue;
        }
        const size_t n = utf8_valid_len(s, i);
        if (n == 0) {
            *out += "\xEF\xBF\xBD";  // U+FFFD for an invalid byte
            ++i;
        } else {
            out->append(s.data() + i, n);
            i += n;
        }
    }
    out->push_back('"');
}

void serialize_to(const Value& v, std::string* out) {
    switch (v.type()) {
        case Type::Null: *out += "null"; break;
        case Type::Bool: *out += v.as_bool() ? "true" : "false"; break;
        case Type::Number:
            if (!std::isfinite(v.as_number()) || v.lexeme().empty()) {
                *out += std::isfinite(v.as_number()) ? format_double(v.as_number()) : "null";
            } else {
                *out += v.lexeme();
            }
            break;
        case Type::String: escape_string(v.as_string(), out); break;
        case Type::Array: {
            out->push_back('[');
            bool first = true;
            for (const Value& e : v.as_array()) {
                if (!first) out->push_back(',');
                first = false;
                serialize_to(e, out);
            }
            out->push_back(']');
            break;
        }
        case Type::Object: {
            out->push_back('{');
            bool first = true;
            for (const auto& kv : v.as_object()) {
                if (!first) out->push_back(',');
                first = false;
                escape_string(kv.first, out);
                out->push_back(':');
                serialize_to(kv.second, out);
            }
            out->push_back('}');
            break;
        }
    }
}

std::string serialize(const Value& v) {
    std::string s;
    serialize_to(v, &s);
    return s;
}

}  // namespace q4m::json
