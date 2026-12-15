// Self-contained RFC 8259 JSON value, strict parser and safe serializer.
//
// Contract: specs/SLICE-4-PRIVATE-SURFACE.md §2.
//  * Zero third-party dependencies.
//  * parse() is strict: exactly one JSON value surrounded by optional
//    JSON whitespace (space, tab, LF, CR); no comments, no trailing commas,
//    no trailing tokens, no leading zeros, no NaN / Infinity, no unescaped
//    control characters (0x00..0x1F) in strings, no invalid UTF-8, no
//    unpaired UTF-16 surrogates in \uXXXX escapes, no duplicate object keys,
//    nesting depth <= kMaxDepth, input size <= kMaxInputBytes.
//  * Numbers keep their source lexeme so integers (e.g. a 64-bit seed) are
//    read back exactly through as_u64() / as_i64().
//  * serialize() always produces valid JSON in valid UTF-8: it escapes '"',
//    '\\' and 0x00..0x1F, copies valid UTF-8 through unchanged and replaces
//    any invalid byte sequence with U+FFFD; non-finite numbers become null.
//
// Pure C++20 (no Metal / Objective-C).
#pragma once

#include <cstddef>
#include <cstdint>
#include <concepts>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace q4m::json {

inline constexpr size_t kMaxDepth = 64;
inline constexpr size_t kMaxInputBytes = 16u * 1024u * 1024u;

enum class Type { Null, Bool, Number, String, Array, Object };

class Value {
public:
    using Array = std::vector<Value>;
    using Object = std::vector<std::pair<std::string, Value>>;  // insertion order, unique keys

    Value() = default;
    Value(std::nullptr_t) {}
    Value(bool b) : type_(Type::Bool), bool_(b) {}
    Value(double d);
    Value(int64_t v);
    Value(uint64_t v);
    // LP64 uses long for int64_t on Linux and long long on Darwin.
    template <std::signed_integral T>
    Value(T v) : Value(static_cast<int64_t>(v)) {}
    template <std::unsigned_integral T>
    Value(T v) : Value(static_cast<uint64_t>(v)) {}
    Value(const char* s) : type_(Type::String), str_(s ? s : "") {}
    Value(std::string s) : type_(Type::String), str_(std::move(s)) {}
    Value(std::string_view s) : type_(Type::String), str_(s) {}
    Value(Array a) : type_(Type::Array), arr_(std::make_shared<Array>(std::move(a))) {}
    Value(Object o) : type_(Type::Object), obj_(std::make_shared<Object>(std::move(o))) {}

    static Value array() { return Value(Array{}); }
    static Value object() { return Value(Object{}); }
    // A number from an already-validated JSON number lexeme (parser use).
    static Value number_lexeme(double d, std::string lexeme);

    Type type() const { return type_; }
    bool is_null() const { return type_ == Type::Null; }
    bool is_bool() const { return type_ == Type::Bool; }
    bool is_number() const { return type_ == Type::Number; }
    bool is_string() const { return type_ == Type::String; }
    bool is_array() const { return type_ == Type::Array; }
    bool is_object() const { return type_ == Type::Object; }

    bool as_bool() const { return bool_; }
    double as_number() const { return num_; }
    const std::string& as_string() const { return str_; }
    const std::string& lexeme() const { return str_; }  // numbers only
    // Exact integer reads (false for non-integers / out of range).
    bool as_u64(uint64_t* out) const;
    bool as_i64(int64_t* out) const;

    const Array& as_array() const;
    const Object& as_object() const;
    size_t size() const;  // array / object element count, else 0

    // Object lookup (nullptr when absent or not an object).
    const Value* find(std::string_view key) const;
    // Object insert-or-replace; converts null to an empty object first.
    Value& set(std::string_view key, Value v);
    // Array append; converts null to an empty array first.
    Value& push(Value v);

private:
    Array& arr_mut();
    Object& obj_mut();

    Type type_ = Type::Null;
    bool bool_ = false;
    double num_ = 0.0;
    std::string str_;  // string payload, or the number lexeme
    std::shared_ptr<Array> arr_;
    std::shared_ptr<Object> obj_;
};

// Strict parse; on failure returns false and sets *err (with byte offset).
bool parse(std::string_view text, Value* out, std::string* err);

// Compact serialization.
std::string serialize(const Value& v);
void serialize_to(const Value& v, std::string* out);

// Appends the quoted, escaped JSON form of `s` to *out.
void escape_string(std::string_view s, std::string* out);

// True when `s` is entirely well-formed UTF-8 (no overlongs, surrogates or
// code points above U+10FFFF), i.e. escape_string() will not substitute U+FFFD.
bool is_valid_utf8(std::string_view s);

}  // namespace q4m::json
