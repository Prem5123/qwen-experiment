// Qwen4 tokenizer (tiktoken-style byte-level BPE) and chat encoding, built from the vocabulary
// stored in the GGUF file. Mirrors the official reference implementation (encoding_qwen4.py):
// ordinary text can never produce control tokens; control tokens are only emitted by the chat
// encoder itself.
#pragma once

#include "common.h"
#include "gguf.h"

namespace q4 {

class Tokenizer {
public:
    static std::unique_ptr<Tokenizer> from_gguf(const GGUFFile& f, std::string* err);
    ~Tokenizer();

    int32_t n_vocab() const;

    // Encode ordinary text. Never emits control tokens: text such as "<think>" or
    // "<|im_end|>" is tokenized as plain characters. Appends to `out`.
    void encode_text(std::string_view text, std::vector<int32_t>& out) const;

    // Raw bytes of a token (control tokens yield their literal spelling, e.g. "<|im_end|>").
    std::string_view token_bytes(int32_t id) const;
    bool is_control(int32_t id) const;

    // Id of a control token by its literal spelling (e.g. "<|im_start|>"), or -1.
    int32_t control_id(std::string_view literal) const;

    // Decode a token sequence to bytes. Control tokens are skipped unless render_control.
    std::string decode(const std::vector<int32_t>& ids, bool render_control = false) const;

private:
    Tokenizer();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Incremental detokenizer: feed token ids, get back only complete UTF-8 sequences so a
// multi-byte character split across tokens is never printed half-way. Bytes that can no longer
// form a valid sequence are emitted as U+FFFD (one per maximal ill-formed subpart, matching
// Python's decode(errors="replace")), so invalid input never stalls the stream.
class Utf8Stream {
public:
    // Appends the bytes of a token and returns the longest prefix that is complete UTF-8.
    std::string push(std::string_view bytes);
    // Returns whatever is left (possibly an incomplete sequence) and clears the buffer.
    std::string flush();
private:
    std::string pending_;
};

// ---- chat encoding -----------------------------------------------------------------------

struct ToolCall {
    std::string id;    // empty = absent (the response parser never sets it)
    std::string name;
    std::string arguments_json;  // JSON object text
};

struct ChatMessage {
    std::string role;               // "system" | "user" | "assistant" | "tool" ("developer" = system)
    std::string content;
    std::string reasoning_content;  // assistant only
    std::vector<ToolCall> tool_calls;  // assistant only
    std::string tool_call_id;       // tool only (empty = absent)
};

struct ChatOptions {
    std::string reasoning_effort = "high";  // "xhigh" | "high" | "low" | "off" ("" = default "high")
    bool preserve_thinking = true;
    bool add_generation_prompt = true;
    std::string tools_json;  // optional JSON array of tool schemas ("" or "[]" for none)
};

// Formats a conversation into model input token ids, exactly as the reference
// encoding_qwen4.py does for text-only conversations. Throws std::invalid_argument where the
// reference raises ValueError (unknown role or reasoning_effort, tool arguments that are not a
// JSON object / list of objects, malformed tools_json).
std::vector<int32_t> encode_chat(const Tokenizer& tok, const std::vector<ChatMessage>& messages,
                                 const ChatOptions& opt);

// Streaming parser for generated tokens: separates reasoning from the visible answer and
// detects end of turn.
class ResponseParser {
public:
    // `prompt_ends_in_think` tells the parser the generation starts inside a reasoning block
    // (the generation prompt ended with the <think> control token).
    ResponseParser(const Tokenizer& tok, bool prompt_ends_in_think);

    enum class Kind { None, Reasoning, Content, ToolCall, End };
    struct Piece {
        Kind kind = Kind::None;
        std::string text;  // complete UTF-8 text to display (may be empty)
    };
    // Feed one generated token; returns the piece of text it produced and which channel it
    // belongs to. Kind::End is returned for an end-of-turn token (<|im_end|> or <|endoftext|>);
    // its text, if any, completes the channel that was open. A token that closes a channel
    // (</think>, the first <tool_call>) returns that channel's final text. Tool-call tokens return
    // Kind::ToolCall with empty text; tool_calls() grows when a </tool_call> closes a valid call.
    // As in the reference, content ends at the first <tool_call>: text between or after calls is
    // dropped (Kind::None). Tokens after the end are ignored.
    Piece push(int32_t id);
    // (addition) Call when generation stops without an end-of-turn token (e.g. a token limit):
    // completes a pending partial UTF-8 sequence of the open channel as U+FFFD, like the
    // reference's final decode, and returns that text. No further tokens are accepted.
    Piece finish();

    const std::string& reasoning() const { return reasoning_; }
    const std::string& content() const { return content_; }
    const std::vector<ToolCall>& tool_calls() const { return tool_calls_; }
    bool done() const { return done_; }

private:
    const Tokenizer& tok_;
    bool in_think_ = false;
    bool in_tool_ = false;
    bool done_ = false;
    Utf8Stream utf8_;
    std::string reasoning_, content_, tool_buf_;
    std::vector<ToolCall> tool_calls_;
    // (additions to the original header)
    bool started_ = false;     // a token has been seen (the reference checks ids[0] == <think>)
    bool after_tool_ = false;  // a <tool_call> has opened: content is over
    int32_t think_open_ = -1, think_close_ = -1, tool_open_ = -1, tool_close_ = -1;
    int32_t im_end_ = -1, eot_ = -1;
    std::string finish_utf8();
    Piece close_stream(Kind kind);
};

}  // namespace q4
