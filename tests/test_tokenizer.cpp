// Checks the C++ tokenizer, chat encoder and response parser token-for-token against vectors
// produced by the official Python reference (tools/gen_tokenizer_vectors.py).
//
// Usage: test_tokenizer [model.gguf] [tests/data/tokenizer_vectors.json]
// Exit status 0 iff every check passes.

#include "gguf.h"
#include "tokenizer.h"

#include <cmath>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>

using namespace q4;

// ---------------------------------------------------------------------------------------------
// Minimal JSON DOM reader for the vector file.
// ---------------------------------------------------------------------------------------------
struct J {
    enum T { Null, Bool, Num, Str, Arr, Obj } t = Null;
    bool b = false;
    double num = 0;
    std::string s;
    std::vector<J> a;
    std::vector<std::pair<std::string, J>> o;
    const J* get(std::string_view k) const {
        for (auto& kv : o)
            if (kv.first == k) return &kv.second;
        return nullptr;
    }
    bool has(std::string_view k) const { return get(k) != nullptr; }
    const J& operator[](std::string_view k) const {
        const J* v = get(k);
        if (!v) throw std::runtime_error("missing key " + std::string(k));
        return *v;
    }
    std::string str_or(std::string_view k, std::string d = "") const {
        const J* v = get(k);
        return (v && v->t == Str) ? v->s : d;
    }
};

class JParser {
public:
    explicit JParser(const std::string& s) : s_(s) {}
    J parse() { J v = value(); ws(); if (i_ != s_.size()) throw err("trailing data"); return v; }
private:
    const std::string& s_;
    size_t i_ = 0;
    std::runtime_error err(const char* m) { return std::runtime_error(std::string("json: ") + m + " at " + std::to_string(i_)); }
    void ws() { while (i_ < s_.size() && std::strchr(" \t\r\n", s_[i_])) ++i_; }
    static void put(std::string& o, uint32_t cp) {
        if (cp < 0x80) o += char(cp);
        else if (cp < 0x800) { o += char(0xC0 | (cp >> 6)); o += char(0x80 | (cp & 63)); }
        else if (cp < 0x10000) { o += char(0xE0 | (cp >> 12)); o += char(0x80 | ((cp >> 6) & 63)); o += char(0x80 | (cp & 63)); }
        else { o += char(0xF0 | (cp >> 18)); o += char(0x80 | ((cp >> 12) & 63)); o += char(0x80 | ((cp >> 6) & 63)); o += char(0x80 | (cp & 63)); }
    }
    uint32_t hex4() {
        if (i_ + 4 > s_.size()) throw err("bad \\u");
        uint32_t u = std::stoul(s_.substr(i_, 4), nullptr, 16);
        i_ += 4;
        return u;
    }
    J value() {
        ws();
        if (i_ >= s_.size()) throw err("eof");
        J v;
        char c = s_[i_];
        if (c == '{') {
            v.t = J::Obj; ++i_; ws();
            if (s_[i_] == '}') { ++i_; return v; }
            while (true) {
                ws(); J k = value(); ws();
                if (s_[i_++] != ':') throw err("expected :");
                v.o.emplace_back(k.s, value()); ws();
                if (s_[i_] == ',') { ++i_; continue; }
                if (s_[i_++] == '}') return v;
                throw err("expected }");
            }
        }
        if (c == '[') {
            v.t = J::Arr; ++i_; ws();
            if (s_[i_] == ']') { ++i_; return v; }
            while (true) {
                v.a.push_back(value()); ws();
                if (s_[i_] == ',') { ++i_; continue; }
                if (s_[i_++] == ']') return v;
                throw err("expected ]");
            }
        }
        if (c == '"') {
            v.t = J::Str; ++i_;
            while (true) {
                char ch = s_[i_++];
                if (ch == '"') return v;
                if (ch != '\\') { v.s += ch; continue; }
                char e = s_[i_++];
                switch (e) {
                    case 'n': v.s += '\n'; break; case 't': v.s += '\t'; break; case 'r': v.s += '\r'; break;
                    case 'b': v.s += '\b'; break; case 'f': v.s += '\f'; break;
                    case 'u': {
                        uint32_t u = hex4();
                        if (u >= 0xD800 && u <= 0xDBFF && s_[i_] == '\\' && s_[i_ + 1] == 'u') {
                            i_ += 2;
                            uint32_t lo = hex4();
                            u = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00);
                        }
                        put(v.s, u);
                        break;
                    }
                    default: v.s += e;
                }
            }
        }
        if (s_.compare(i_, 4, "null") == 0) { i_ += 4; return v; }
        if (s_.compare(i_, 4, "true") == 0) { i_ += 4; v.t = J::Bool; v.b = true; return v; }
        if (s_.compare(i_, 5, "false") == 0) { i_ += 5; v.t = J::Bool; return v; }
        size_t st = i_;
        while (i_ < s_.size() && std::strchr("+-0123456789.eE", s_[i_])) ++i_;
        if (st == i_) throw err("bad value");
        v.t = J::Num;
        v.num = std::stod(s_.substr(st, i_ - st));
        return v;
    }
};

// ---------------------------------------------------------------------------------------------
static int g_fail = 0;

static std::string show(std::string_view s, size_t max = 80) {
    std::string o;
    for (unsigned char c : s.substr(0, max)) {
        if (c == '\n') o += "\\n";
        else if (c == '\t') o += "\\t";
        else if (c == '\r') o += "\\r";
        else if (c < 0x20 || c == 0x7f) { char b[8]; std::snprintf(b, sizeof b, "\\x%02x", c); o += b; }
        else o += char(c);
    }
    if (s.size() > max) o += "...";
    return "\"" + o + "\"";
}

static std::string show_ids(const std::vector<int32_t>& v, size_t from, size_t n = 8) {
    std::string o = "[";
    for (size_t i = from; i < v.size() && i < from + n; ++i) o += (i > from ? " " : "") + std::to_string(v[i]);
    if (v.size() > from + n) o += " ...";
    return o + "]";
}

static std::vector<int32_t> ids_of(const J& a) {
    std::vector<int32_t> v;
    v.reserve(a.a.size());
    for (auto& x : a.a) v.push_back(int32_t(x.num));
    return v;
}

// Reports a token mismatch; returns true if equal.
static bool compare_ids(const char* what, const std::string& label, const std::vector<int32_t>& want,
                        const std::vector<int32_t>& got, int& shown) {
    if (want == got) return true;
    if (shown++ < 10) {
        size_t k = 0;
        while (k < want.size() && k < got.size() && want[k] == got[k]) ++k;
        size_t from = k > 2 ? k - 2 : 0;
        std::printf("  MISMATCH %s %s: first diff at token %zu (len want %zu got %zu)\n    want %s\n    got  %s\n",
                    what, label.c_str(), k, want.size(), got.size(), show_ids(want, from).c_str(),
                    show_ids(got, from).c_str());
    }
    return false;
}

static std::string from_hex(const std::string& h) {
    std::string o;
    for (size_t i = 0; i + 1 < h.size(); i += 2) o += char(std::stoi(h.substr(i, 2), nullptr, 16));
    return o;
}

static void report(const char* cat, int pass, int total) {
    std::printf("%-28s %5d / %5d passed%s\n", cat, pass, total, pass == total ? "" : "   <-- FAIL");
    if (pass != total) g_fail++;
}

// ---------------------------------------------------------------------------------------------
static void test_encode_text(const Tokenizer& tok, const J& cases) {
    int pass = 0, total = 0, shown = 0, rt_pass = 0, rt_total = 0;
    for (size_t i = 0; i < cases.a.size(); ++i) {
        const J& c = cases.a[i];
        std::string text = c.has("hex") ? from_hex(c["hex"].s) : c["text"].s;
        std::vector<int32_t> got;
        tok.encode_text(text, got);
        ++total;
        if (compare_ids("encode_text", "#" + std::to_string(i) + " " + show(text), ids_of(c["ids"]), got, shown)) ++pass;
        if (!c.has("hex")) {  // round trip for valid UTF-8 input
            ++rt_total;
            if (tok.decode(got) == text) ++rt_pass;
            else if (shown++ < 10) std::printf("  ROUNDTRIP #%zu %s\n", i, show(text).c_str());
        }
    }
    report("encode_text", pass, total);
    report("decode(encode_text) roundtrip", rt_pass, rt_total);
}

static std::vector<ChatMessage> messages_of(const J& arr) {
    std::vector<ChatMessage> out;
    for (auto& m : arr.a) {
        ChatMessage cm;
        cm.role = m["role"].s;
        cm.content = m.str_or("content");
        cm.reasoning_content = m.str_or("reasoning_content");
        cm.tool_call_id = m.str_or("tool_call_id");
        if (const J* tcs = m.get("tool_calls"))
            for (auto& t : tcs->a) cm.tool_calls.push_back({t.str_or("id"), t["name"].s, t["arguments"].s});
        out.push_back(std::move(cm));
    }
    return out;
}

static void test_chat(const Tokenizer& tok, const J& cases) {
    int pass = 0, total = 0, shown = 0, err_pass = 0, err_total = 0;
    for (auto& c : cases.a) {
        const J& o = c["options"];
        ChatOptions opt;
        opt.reasoning_effort = o["reasoning_effort"].s;
        opt.preserve_thinking = o["preserve_thinking"].b;
        opt.add_generation_prompt = o["add_generation_prompt"].b;
        opt.tools_json = o.str_or("tools");
        std::vector<ChatMessage> msgs = messages_of(c["messages"]);
        const std::string name = c["name"].s;
        if (c.has("error")) {
            ++err_total;
            try {
                encode_chat(tok, msgs, opt);
                if (shown++ < 10) std::printf("  MISSING ERROR chat %s (reference: %s)\n", name.c_str(), c["error"].s.c_str());
            } catch (const std::invalid_argument&) {
                ++err_pass;
            }
            continue;
        }
        ++total;
        try {
            std::vector<int32_t> got = encode_chat(tok, msgs, opt);
            if (compare_ids("chat", name, ids_of(c["ids"]), got, shown)) ++pass;
            else if (shown <= 10) std::printf("    got text: %s\n", show(tok.decode(got, true), 2000).c_str());
        } catch (const std::exception& e) {
            if (shown++ < 10) std::printf("  EXCEPTION chat %s: %s\n", name.c_str(), e.what());
        }
    }
    report("encode_chat", pass, total);
    report("encode_chat error cases", err_pass, err_total);
}

struct ParseResult {
    std::string reasoning, content, streamed_reasoning, streamed_content;
    std::vector<ToolCall> calls;
};

static ParseResult run_parser(const Tokenizer& tok, const std::vector<int32_t>& ids, bool prompt_in_think) {
    ResponseParser p(tok, prompt_in_think);
    ParseResult r;
    ResponseParser::Kind last = ResponseParser::Kind::None;
    for (int32_t id : ids) {
        auto piece = p.push(id);
        auto k = piece.kind == ResponseParser::Kind::End ? last : piece.kind;
        if (k == ResponseParser::Kind::Reasoning) r.streamed_reasoning += piece.text;
        if (k == ResponseParser::Kind::Content) r.streamed_content += piece.text;
        if (piece.kind != ResponseParser::Kind::None && piece.kind != ResponseParser::Kind::End) last = piece.kind;
    }
    if (!p.done()) {  // generation stopped without an end-of-turn token
        auto piece = p.finish();
        if (piece.kind == ResponseParser::Kind::Reasoning) r.streamed_reasoning += piece.text;
        if (piece.kind == ResponseParser::Kind::Content) r.streamed_content += piece.text;
    }
    r.reasoning = p.reasoning();
    r.content = p.content();
    r.calls = p.tool_calls();
    return r;
}

static void test_parse(const Tokenizer& tok, const J& cases) {
    const int32_t think = tok.control_id("<think>");
    int pass = 0, total = 0, shown = 0;
    for (auto& c : cases.a) {
        std::vector<int32_t> ids = ids_of(c["ids"]);
        std::string want_r = c["reasoning"].t == J::Str ? c["reasoning"].s : "";
        std::string want_c = c["content"].t == J::Str ? c["content"].s : "";
        // Variant A: all ids, parser not told about a prefilled <think> (it sees ids[0]).
        // Variant B: generation prompt ended with <think>: feed ids[1:] with prompt_in_think.
        std::vector<std::pair<std::string, ParseResult>> runs;
        runs.emplace_back("A", run_parser(tok, ids, false));
        if (!ids.empty() && ids[0] == think)
            runs.emplace_back("B", run_parser(tok, std::vector<int32_t>(ids.begin() + 1, ids.end()), true));
        for (auto& [variant, r] : runs) {
            ++total;
            std::string why;
            if (r.reasoning != want_r) why += " reasoning: want " + show(want_r) + " got " + show(r.reasoning);
            if (r.content != want_c) why += " content: want " + show(want_c) + " got " + show(r.content);
            if (r.streamed_reasoning != r.reasoning) why += " streamed reasoning differs";
            if (r.streamed_content != r.content) why += " streamed content differs";
            const J& tcs = c["tool_calls"];
            if (tcs.a.size() != r.calls.size()) {
                why += " tool_calls: want " + std::to_string(tcs.a.size()) + " got " + std::to_string(r.calls.size());
            } else {
                for (size_t k = 0; k < r.calls.size(); ++k) {
                    if (r.calls[k].name != tcs.a[k]["name"].s) why += " call name " + show(r.calls[k].name);
                    if (r.calls[k].arguments_json != tcs.a[k]["arguments_json"].s)
                        why += " args: want " + show(tcs.a[k]["arguments_json"].s, 400) + " got " + show(r.calls[k].arguments_json, 400);
                }
            }
            if (why.empty()) ++pass;
            else if (shown++ < 10) std::printf("  MISMATCH parse %s/%s:%s\n", c["name"].s.c_str(), variant.c_str(), why.c_str());
        }
    }
    report("response parse", pass, total);
}

// README-tokenizer.md worked example, ids copied from the README.
static void test_readme(const Tokenizer& tok) {
    const std::vector<int32_t> want = {248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046,
                                       198, 248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300,
                                       10278, 11140, 13, 361, 26003, 29, 248046, 198, 248045, 74455, 198, 248068};
    ChatMessage m;
    m.role = "user";
    m.content = "Write a Python function to merge two sorted linked lists. <think>";
    ChatOptions opt;
    opt.reasoning_effort = "high";
    opt.preserve_thinking = true;
    opt.add_generation_prompt = true;
    int shown = 0;
    report("README example", compare_ids("readme", "", want, encode_chat(tok, {m}, opt), shown) ? 1 : 0, 1);
}

static void test_api(const Tokenizer& tok) {
    int pass = 0, total = 0;
    auto check = [&](bool ok, const char* what) { ++total; if (ok) ++pass; else std::printf("  API FAIL: %s\n", what); };
    check(tok.n_vocab() == 248320, "n_vocab");
    check(tok.control_id("<|endoftext|>") == 248044, "endoftext id");
    check(tok.control_id("<|im_start|>") == 248045 && tok.control_id("<|im_end|>") == 248046, "im ids");
    check(tok.control_id("<tool_call>") == 248058 && tok.control_id("</tool_call>") == 248059, "tool_call ids");
    check(tok.control_id("<think>") == 248068 && tok.control_id("</think>") == 248069, "think ids");
    check(tok.control_id("<|reserved_token_248100|>") == 248100, "reserved name");
    check(tok.control_id("hello") == -1, "unknown literal");
    check(tok.is_control(248044) && tok.is_control(248319) && !tok.is_control(248043) && !tok.is_control(0), "is_control");
    check(tok.token_bytes(248046) == "<|im_end|>", "control bytes");
    check(tok.token_bytes(220) == " " && tok.token_bytes(198) == "\n", "byte-level decoding");
    check(tok.decode({248045, 846, 198, 248046}) == "user\n", "decode skips control");
    check(tok.decode({248045, 846, 248046}, true) == "<|im_start|>user<|im_end|>", "decode render_control");
    std::vector<int32_t> v;
    tok.encode_text("<|im_end|>", v);
    bool no_ctrl = true;
    for (int32_t id : v) no_ctrl &= !tok.is_control(id);
    check(no_ctrl, "encode_text never emits control tokens");
    report("API", pass, total);
}

// Python bytes.decode("utf-8", "replace") equivalence for Utf8Stream on hand-made cases, plus
// chunking-invariance on random byte strings.
static void test_utf8_stream() {
    int pass = 0, total = 0;
    const std::string R = "\xEF\xBF\xBD";
    auto stream_all = [&](const std::vector<std::string>& chunks) {
        Utf8Stream s;
        std::string out;
        for (auto& c : chunks) out += s.push(c);
        std::string rest = s.flush();
        if (!rest.empty()) out += R;
        return out;
    };
    struct Case { std::vector<std::string> chunks; std::string want; };
    // Expected values computed with Python: b"...".decode("utf-8", "replace").
    std::vector<Case> cases = {
        {{"\xE4", "\xB8", "\xAD"}, "\xE4\xB8\xAD"},
        {{"a\xF0\x9F", "\x98\x80" "b"}, "a\xF0\x9F\x98\x80" "b"},
        {{"\x80"}, R},
        {{"\xE4\xB8", "x"}, R + "x"},
        {{"\xED\xA0\x80"}, R + R + R},
        {{"\xF0\x9F\x98"}, R},
        {{"\xC0\xAF"}, R + R},
        {{"\xE0\x80\xAF"}, R + R + R},
        {{"\xF4\x90\x80\x80"}, R + R + R + R},
        {{"\xF0\x28\x8C\xBC"}, R + "(" + R + R},
        {{"\xE2\x82", "\x28"}, R + "("},
        {{"ok", "", "\xFF\xFE", "!"}, "ok" + R + R + "!"},
    };
    for (auto& c : cases) {
        ++total;
        if (stream_all(c.chunks) == c.want) ++pass;
        else std::printf("  UTF8 FAIL %s\n", show(stream_all(c.chunks)).c_str());
    }
    // An invalid byte must be emitted immediately (no stall).
    {
        Utf8Stream s;
        ++total;
        if (s.push("\xE4\xB8") == "" && s.push("\x41") == R + "A") ++pass;
        else std::printf("  UTF8 FAIL stall\n");
    }
    std::mt19937 rng(7);
    for (int it = 0; it < 2000; ++it) {
        std::string bytes;
        int n = rng() % 24;
        for (int k = 0; k < n; ++k) {
            uint32_t r = rng() % 10;
            bytes += char(r < 3 ? 'a' + rng() % 26 : r < 6 ? 0x80 + rng() % 64 : 0xC0 + rng() % 64);
        }
        std::vector<std::string> one = {bytes}, many;
        for (size_t k = 0; k < bytes.size();) {
            size_t len = 1 + rng() % 3;
            many.push_back(bytes.substr(k, len));
            k += len;
        }
        ++total;
        if (stream_all(one) == stream_all(many)) ++pass;
    }
    report("Utf8Stream", pass, total);
}

static void bench(const Tokenizer& tok, const J& cases) {
    std::string corpus;
    for (auto& c : cases.a)
        if (c.has("text")) corpus += c["text"].s;
    size_t base = corpus.size();
    while (corpus.size() < (size_t(32) << 20)) corpus.append(corpus, 0, std::min(base, (size_t(32) << 20) - corpus.size()));
    std::vector<int32_t> out;
    double t0 = now_sec();
    tok.encode_text(corpus, out);
    double t1 = now_sec();
    std::printf("throughput: encode_text %.1f MB in %.3f s = %.1f MB/s (%zu tokens, %.2f M tok/s)\n",
                corpus.size() / 1e6, t1 - t0, corpus.size() / 1e6 / (t1 - t0), out.size(), out.size() / 1e6 / (t1 - t0));
    // English/code-heavy text (typical prompts).
    std::string code;
    for (auto& c : cases.a)
        if (c.has("text") && c["text"].s.size() > 20000 && c["text"].s.find("def ") != std::string::npos) code = c["text"].s;
    if (!code.empty()) {
        std::string big;
        while (big.size() < (size_t(16) << 20)) big += code;
        out.clear();
        t0 = now_sec();
        tok.encode_text(big, out);
        t1 = now_sec();
        std::printf("throughput: Python source %.1f MB = %.1f MB/s (%.2f M tok/s)\n", big.size() / 1e6,
                    big.size() / 1e6 / (t1 - t0), out.size() / 1e6 / (t1 - t0));
    }
}

int main(int argc, char** argv) {
    std::string model = argc > 1 ? argv[1] : "models/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf";
    std::string vec = argc > 2 ? argv[2] : "tests/data/tokenizer_vectors.json";
    std::string err;
    double t0 = now_sec();
    auto gguf = GGUFFile::open(model, &err);
    if (!gguf) { std::printf("cannot open %s: %s\n", model.c_str(), err.c_str()); return 2; }
    auto tok = Tokenizer::from_gguf(*gguf, &err);
    if (!tok) { std::printf("tokenizer load failed: %s\n", err.c_str()); return 2; }
    std::printf("tokenizer loaded in %.3f s\n", now_sec() - t0);
    std::ifstream in(vec, std::ios::binary);
    if (!in) { std::printf("cannot open %s\n", vec.c_str()); return 2; }
    std::stringstream ss;
    ss << in.rdbuf();
    std::string text = ss.str();
    J root = JParser(text).parse();

    test_api(*tok);
    test_readme(*tok);
    test_utf8_stream();
    test_encode_text(*tok, root["encode_text"]);
    test_chat(*tok, root["chat"]);
    test_parse(*tok, root["parse"]);
    bench(*tok, root["encode_text"]);
    std::printf(g_fail ? "FAILED (%d categories)\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
