// Qwen4 byte-level BPE tokenizer loaded from GGUF metadata, plus the Qwen4
// ChatML formatter.
//
// Contract: specs/SLICE-1-GGUF-ENGRAM.md §4.
//  * Control (type 3) and user-defined (type 4) tokens are matched first,
//    longest match wins, via a byte trie (linear in input length).
//  * Remaining text is pre-tokenized with the Qwen2 / Qwen3.5 regex
//    (hand-coded, Unicode 13 L/M/N tables embedded), mapped through the GPT-2
//    byte-to-unicode table and merged with a rank-ordered priority queue
//    (O(m log m) per pre-token; no quadratic blowup).
//  * decode() maps byte-level unicode back to the exact raw bytes.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "gguf.hpp"

namespace q4m {

enum class TokenType : int32_t {
    UNDEFINED = 0, NORMAL = 1, UNKNOWN = 2, CONTROL = 3, USER_DEFINED = 4, UNUSED = 5, BYTE = 6,
};

enum class PreTokenizer {
    Qwen2,   // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    Qwen35,  // same with [\p{L}\p{M}]+ letter runs and \p{M} excluded from the punctuation run
};

// Unicode helpers (exposed for tests).
// Category class of a code point: 0 = other, 1 = letter (L*), 2 = mark (M*), 3 = number (N*).
int unicode_class(uint32_t cp);
bool unicode_is_whitespace(uint32_t cp);
// Decodes one UTF-8 sequence at s[i]. Invalid / truncated / overlong /
// surrogate sequences yield U+FFFD with length 1.
uint32_t utf8_decode_one(std::string_view s, size_t i, size_t* len);
void utf8_append(std::string* out, uint32_t cp);
// Length of the longest prefix of `s` that does not end inside an incomplete
// (but so far valid) multi-byte sequence. For streaming detokenization.
size_t utf8_complete_prefix_len(std::string_view s);

// Splits `text` into pre-token byte ranges [begin, end).
std::vector<std::pair<size_t, size_t>> pretokenize(std::string_view text, PreTokenizer kind);

// GPT-2 byte <-> unicode code point mapping.
uint32_t byte_to_unicode(uint8_t b);
int unicode_to_byte(uint32_t cp);  // -1 if cp is not in the mapping

class Tokenizer {
public:
    Tokenizer();
    ~Tokenizer();
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;

    bool load(const GGUFModel& model, std::string* err);

    // Encodes raw UTF-8 (or arbitrary bytes). With parse_special, control and
    // user-defined token texts are emitted as their single ids. Never adds BOS.
    bool encode(std::string_view text, std::vector<int32_t>* out, std::string* err, bool parse_special = true) const;

    // Raw bytes of one token (control / user-defined tokens render their text).
    bool decode_piece(int32_t id, std::string* out, std::string* err) const;
    bool decode(std::span<const int32_t> ids, std::string* out, std::string* err) const;

    int32_t token_id(std::string_view text) const;  // -1 if absent
    size_t n_vocab() const { return tokens_.size(); }
    size_t n_merges() const { return n_merges_; }
    size_t n_special() const { return n_special_; }
    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    TokenType token_type(int32_t id) const;
    PreTokenizer pre() const { return pre_; }
    const std::string& pre_name() const { return pre_name_; }

private:
    struct TrieNode;
    bool bpe_word(std::string_view word, std::vector<int32_t>* out, std::string* err) const;

    std::vector<std::string> tokens_;
    std::vector<TokenType> types_;
    std::vector<std::string> pieces_;     // decoded raw bytes per token
    std::vector<uint8_t> piece_ok_;       // 0 if the token text is not byte-level decodable
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> merge_rank_;  // "left right" -> rank
    size_t n_merges_ = 0, n_special_ = 0;
    int32_t bos_id_ = -1, eos_id_ = -1;
    PreTokenizer pre_ = PreTokenizer::Qwen2;
    std::string pre_name_;
    std::unique_ptr<TrieNode> special_trie_;
};

// One OpenAI-style function call made by the assistant.
struct ToolCall {
    std::string id;         // e.g. "call_q4m_1" (parse_assistant_output leaves it empty; the server assigns it)
    std::string name;
    std::string arguments;  // JSON string
};

// One OpenAI-style function tool offered to the model.
struct ToolDef {
    std::string name;
    std::string description;
    std::string parameters_json;  // canonical JSON object string, e.g. "{}"
};

// The trailing members are defaulted, so every existing {role, content}
// initializer keeps compiling (and meaning) exactly what it did.
struct ChatMessage {
    std::string role;                      // "system" | "developer" | "user" | "assistant" | "tool"
    std::string content;
    std::string tool_call_id = {};         // optional (role == "tool")
    std::string name = {};                 // optional (role == "tool")
    std::vector<ToolCall> tool_calls = {};  // optional (role == "assistant")
    std::string reasoning_content = {};
    std::vector<std::string> content_parts = {};  // preserve text-part BPE boundaries when supplied
};

enum class ReasoningEffort { Unspecified, Off, Low, High, XHigh };
bool parse_reasoning_effort(std::string_view s, ReasoningEffort* out);
std::string_view reasoning_effort_name(ReasoningEffort e);
bool resolve_reasoning_effort(std::optional<bool> enable_thinking, ReasoningEffort reasoning_effort,
                              ReasoningEffort* effective, std::string* err);

struct EncodeSegment {
    std::string text;
    bool allow_special = false;
    bool operator==(const EncodeSegment&) const = default;
};

struct ChatFormatOptions {
    std::optional<bool> enable_thinking;
    ReasoningEffort reasoning_effort = ReasoningEffort::Unspecified;
    bool add_generation_prompt = true;
    bool preserve_thinking = true;
};

bool format_chat_segments(const std::vector<ChatMessage>& messages, const std::vector<ToolDef>& tools,
                          const ChatFormatOptions& opt, std::vector<EncodeSegment>* out, std::string* err);
bool format_chat_turn_continuation_segments(std::string_view user_message, ReasoningEffort effective_effort,
                                            bool prepend_im_end, std::vector<EncodeSegment>* out, std::string* err);
// Optional cumulative offsets let cache checkpoints use the actual encoded prefix.
bool encode_chat_segments(const Tokenizer& tok, const std::vector<EncodeSegment>& segs,
                          std::vector<int32_t>* ids, std::string* err, std::vector<size_t>* ends = nullptr);

// Display helpers only. Inference must preserve each segment's allow_special flag.
bool format_chat(const std::vector<ChatMessage>& messages, bool enable_thinking, std::string* out, std::string* err,
                 bool add_generation_prompt = true);

bool format_chat_with_tools(const std::vector<ChatMessage>& messages, const std::vector<ToolDef>& tools,
                            bool enable_thinking, std::string* out, std::string* err,
                            bool add_generation_prompt = true);

// Raw assistant text split into reasoning, body, content and tool calls.
struct ParsedAssistantOutput {
    std::string reasoning;            // text inside <think> ... </think> (trimmed)
    std::string body;                 // text after the reasoning ("" while reasoning is still open)
    std::string content;              // body minus every valid <tool_call> block, blank lines trimmed
    std::vector<ToolCall> tool_calls;  // in order of appearance; ids left empty
    bool reasoning_open = false;      // <think> was never closed
};

// Splits raw model output. started_inside_think: the prompt already opened
// "<think>" (generation prompt with thinking enabled), so the text starts in
// the reasoning; otherwise a leading "<think>" (after whitespace) opens it.
// Every <tool_call>...</tool_call> in the body is parsed as
//  1. JSON {"name": "...", "arguments": <object | JSON string>} (object
//     arguments are re-serialized compactly; string arguments must hold
//     valid JSON and are kept verbatim; absent / null arguments are "{}"), or
//  2. Qwen XML <function=NAME><parameter=KEY>VALUE</parameter>...</function>
//     (one leading / trailing newline of each VALUE dropped; a VALUE that is
//     a JSON object, array, number, true, false or null keeps its JSON type,
//     anything else becomes a JSON string).
// A malformed or unterminated block stays verbatim in `content`.
ParsedAssistantOutput parse_assistant_output(std::string_view raw, bool started_inside_think);

// The tool-call extraction step on its own (used by the streaming server
// path for the text that follows the first "<tool_call>"): appends the valid
// calls to *calls and returns `body` without them (not trimmed).
std::string extract_tool_calls(std::string_view body, std::vector<ToolCall>* calls);

// Content trimming used by parse_assistant_output: drops leading
// whitespace-only lines and all trailing whitespace.
std::string trim_blank_lines(std::string_view s);

}  // namespace q4m
