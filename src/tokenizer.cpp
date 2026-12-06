// Qwen4 tokenizer and chat encoding. See tokenizer.h.
//
// Reference: the vendor's tokenization_qwen4.py (tiktoken BPE + pre-tokenization regex) and
// encoding_qwen4.py (chat protocol and response parser). Everything here is a port of those
// files; comments point out the reference behaviour each piece reproduces. Test vectors produced
// by running the reference live in tests/data/tokenizer_vectors.json
// (tools/gen_tokenizer_vectors.py), checked by tests/test_tokenizer.cpp.

#include "tokenizer.h"

#include "unicode_tables.h"

#include <algorithm>
#include <charconv>
#include <iterator>
#include <cmath>
#include <queue>
#include <stdexcept>
#include <unordered_map>

namespace q4 {

// =============================================================================================
// UTF-8 helpers
// =============================================================================================
namespace {

constexpr char kReplacement[] = "\xEF\xBF\xBD";  // U+FFFD

// Length of the well-formed UTF-8 sequence starting at s[0] (Unicode Table 3-7), 0 if the
// bytes there are not a complete well-formed sequence. `avail` = bytes available.
// If `incomplete` is non-null it is set when the available bytes are a valid but truncated
// prefix of a sequence (more bytes could still make it valid).
// When the result is 0 and !incomplete, `*bad_len` receives the length of the maximal
// ill-formed subpart to replace with one U+FFFD (the W3C/Unicode "maximal subpart" practice,
// which is what Python's bytes.decode("utf-8", "replace") does).
inline size_t utf8_seq(const uint8_t* s, size_t avail, bool* incomplete, size_t* bad_len) {
    if (incomplete) *incomplete = false;
    const uint8_t c = s[0];
    if (c < 0x80) return 1;
    size_t need;
    uint8_t lo = 0x80, hi = 0xBF;  // allowed range of the second byte
    if (c >= 0xC2 && c <= 0xDF) need = 2;
    else if (c == 0xE0) { need = 3; lo = 0xA0; }
    else if (c >= 0xE1 && c <= 0xEC) need = 3;
    else if (c == 0xED) { need = 3; hi = 0x9F; }
    else if (c >= 0xEE && c <= 0xEF) need = 3;
    else if (c == 0xF0) { need = 4; lo = 0x90; }
    else if (c >= 0xF1 && c <= 0xF3) need = 4;
    else if (c == 0xF4) { need = 4; hi = 0x8F; }
    else { if (bad_len) *bad_len = 1; return 0; }  // 80..C1, F5..FF: never valid
    for (size_t k = 1; k < need; ++k) {
        if (k >= avail) {
            if (incomplete) *incomplete = true;
            if (bad_len) *bad_len = k;
            return 0;
        }
        const uint8_t b = s[k];
        const uint8_t l = (k == 1) ? lo : 0x80, h = (k == 1) ? hi : 0xBF;
        if (b < l || b > h) { if (bad_len) *bad_len = k; return 0; }
    }
    return need;
}

// Decodes the code point of a well-formed sequence of length `len`.
inline uint32_t utf8_cp(const uint8_t* s, size_t len) {
    switch (len) {
        case 1: return s[0];
        case 2: return ((s[0] & 0x1Fu) << 6) | (s[1] & 0x3Fu);
        case 3: return ((s[0] & 0x0Fu) << 12) | ((s[1] & 0x3Fu) << 6) | (s[2] & 0x3Fu);
        default: return ((s[0] & 0x07u) << 18) | ((s[1] & 0x3Fu) << 12) | ((s[2] & 0x3Fu) << 6) | (s[3] & 0x3Fu);
    }
}

inline void utf8_append(std::string& out, uint32_t cp) {
    if (cp < 0x80) out += char(cp);
    else if (cp < 0x800) { out += char(0xC0 | (cp >> 6)); out += char(0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) {
        out += char(0xE0 | (cp >> 12)); out += char(0x80 | ((cp >> 6) & 0x3F)); out += char(0x80 | (cp & 0x3F));
    } else {
        out += char(0xF0 | (cp >> 18)); out += char(0x80 | ((cp >> 12) & 0x3F));
        out += char(0x80 | ((cp >> 6) & 0x3F)); out += char(0x80 | (cp & 0x3F));
    }
}

// True if the whole string is well-formed UTF-8 (fast path for ASCII runs).
bool utf8_valid(std::string_view sv) {
    const uint8_t* s = reinterpret_cast<const uint8_t*>(sv.data());
    size_t n = sv.size(), i = 0;
    while (i < n) {
        if (s[i] < 0x80) { ++i; continue; }
        size_t len = utf8_seq(s + i, n - i, nullptr, nullptr);
        if (len == 0) return false;
        i += len;
    }
    return true;
}

// Replaces every maximal ill-formed subpart with U+FFFD (== Python decode(errors="replace")).
std::string utf8_sanitize(std::string_view sv) {
    const uint8_t* s = reinterpret_cast<const uint8_t*>(sv.data());
    size_t n = sv.size(), i = 0;
    std::string out;
    out.reserve(n + 8);
    while (i < n) {
        size_t bad = 1;
        size_t len = utf8_seq(s + i, n - i, nullptr, &bad);
        if (len) { out.append(sv.data() + i, len); i += len; }
        else { out += kReplacement; i += bad; }
    }
    return out;
}

// =============================================================================================
// Unicode character classes of the pre-tokenizer regex (tables from tools/gen_unicode_tables.py)
// =============================================================================================

enum CharClass : uint8_t { kOther = 0, kLM = 1, kNum = 2, kWS = 3 };

// Two-stage lookup table: stage1[cp >> 7] selects a 128-entry block in stage2.
struct ClassTable {
    std::vector<uint16_t> stage1;
    std::vector<uint8_t> stage2;
    ClassTable() {
        std::vector<uint8_t> flat(0x110000, kOther);
        auto fill = [&](const uint32_t (*r)[2], size_t n, CharClass c) {
            for (size_t i = 0; i < n; ++i)
                for (uint32_t cp = r[i][0]; cp <= r[i][1]; ++cp) flat[cp] = c;
        };
        fill(unicode::kLetterMark, std::size(unicode::kLetterMark), kLM);
        fill(unicode::kNumber, std::size(unicode::kNumber), kNum);
        fill(unicode::kWhiteSpace, std::size(unicode::kWhiteSpace), kWS);
        std::unordered_map<std::string, uint16_t> seen;
        stage1.resize(0x110000 >> 7);
        for (size_t b = 0; b < stage1.size(); ++b) {
            std::string key(reinterpret_cast<const char*>(&flat[b << 7]), 128);
            auto it = seen.find(key);
            if (it == seen.end()) {
                uint16_t idx = uint16_t(stage2.size() >> 7);
                stage2.insert(stage2.end(), key.begin(), key.end());
                it = seen.emplace(std::move(key), idx).first;
            }
            stage1[b] = it->second;
        }
    }
    inline uint8_t operator()(uint32_t cp) const {
        return stage2[(size_t(stage1[cp >> 7]) << 7) | (cp & 127)];
    }
};

const ClassTable& class_table() {
    static const ClassTable t;
    return t;
}

// Python str.isspace(), used by str.strip() in the chat encoder.
bool py_isspace(uint32_t cp) {
    for (const auto& r : unicode::kPySpace)
        if (cp >= r[0] && cp <= r[1]) return true;
    return false;
}

// Letters X for which "'X" is a contraction ('s 't 'm 'd, case-insensitive incl. U+017F).
bool contraction_single(uint32_t cp) {
    for (uint32_t c : unicode::kContractionSingle)
        if (c == cp) return true;
    return false;
}

// Python str.strip() on UTF-8 text (only strips well-formed code points).
std::string_view py_strip(std::string_view sv) {
    const uint8_t* s = reinterpret_cast<const uint8_t*>(sv.data());
    size_t b = 0, e = sv.size();
    while (b < e) {
        size_t len = utf8_seq(s + b, e - b, nullptr, nullptr);
        if (!len || !py_isspace(utf8_cp(s + b, len))) break;
        b += len;
    }
    while (e > b) {
        size_t st = e - 1;  // find the start of the last code point
        while (st > b && (s[st] & 0xC0) == 0x80 && e - st < 4) --st;
        size_t len = utf8_seq(s + st, e - st, nullptr, nullptr);
        if (len != e - st || !py_isspace(utf8_cp(s + st, len))) break;
        e = st;
    }
    return sv.substr(b, e - b);
}

// =============================================================================================
// Pre-tokenizer: hand-written equivalent of the reference regex (tiktoken/fancy-regex,
// leftmost-first alternation with backtracking):
//
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)          A1 contractions
//   |[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+       A2 optional prefix char + letter/mark run
//   |\p{N}                                 A3 one digit
//   | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*        A4 punctuation/symbol run (+ trailing newlines)
//   |\s*[\r\n]+                            A5 whitespace ending in a newline
//   |\s+(?!\S)                             A6 whitespace not followed by non-space
//   |\s+                                   A7 any whitespace
//
// Input must be well-formed UTF-8.
// =============================================================================================

struct Scanner {
    const uint8_t* s;
    size_t n;
    const ClassTable& ct;

    // Decodes the code point at i (i < n); sets len.
    inline uint32_t cp_at(size_t i, size_t& len) const {
        uint8_t c = s[i];
        if (c < 0x80) { len = 1; return c; }
        len = (c >= 0xF0) ? 4 : (c >= 0xE0) ? 3 : 2;
        return utf8_cp(s + i, len);
    }
    inline uint8_t cls_at(size_t i, size_t& len) const { return ct(cp_at(i, len)); }

    // End of the maximal run of class `c` starting at i.
    inline size_t run_end(size_t i, uint8_t c) const {
        while (i < n) {
            size_t l;
            if (cls_at(i, l) != c) break;
            i += l;
        }
        return i;
    }
    inline size_t skip_crlf(size_t i) const {
        while (i < n && (s[i] == '\r' || s[i] == '\n')) ++i;
        return i;
    }
    static inline bool ieq(uint8_t c, char lower) { return c == uint8_t(lower) || c == uint8_t(lower - 32); }

    // Returns the end of the piece starting at i (i < n).
    size_t next(size_t i) const {
        size_t l0;
        const uint32_t c0 = cp_at(i, l0);
        const uint8_t k0 = ct(c0);
        const size_t i1 = i + l0;  // start of the next char
        // A1: contractions (ASCII apostrophe only).
        if (c0 == '\'' && i1 < n) {
            size_t l1;
            uint32_t c1 = cp_at(i1, l1);
            if (contraction_single(c1)) return i1 + l1;
            if (i1 + 1 < n) {
                uint8_t a = s[i1], b = s[i1 + 1];
                if ((ieq(a, 'r') && ieq(b, 'e')) || (ieq(a, 'v') && ieq(b, 'e')) || (ieq(a, 'l') && ieq(b, 'l')))
                    return i1 + 2;
            }
        }
        // A2: letter/mark run, optionally preceded by one char that is not \r, \n, L or N.
        // (An M char in the prefix slot gives the same piece as an M char starting the run.)
        if (k0 == kLM) return run_end(i1, kLM);
        if (k0 != kNum && c0 != '\r' && c0 != '\n' && i1 < n) {
            size_t l1;
            if (cls_at(i1, l1) == kLM) return run_end(i1 + l1, kLM);
        }
        // A3: a single number char.
        if (k0 == kNum) return i1;
        // A4: optional space + run of "other" chars + trailing \r/\n.
        if (c0 == ' ' && i1 < n) {
            size_t l1;
            if (cls_at(i1, l1) == kOther) return skip_crlf(run_end(i1 + l1, kOther));
        }
        if (k0 == kOther) return skip_crlf(run_end(i1, kOther));
        // k0 == kWS. Scan the maximal whitespace run, remembering the last newline and the
        // start of the last char.
        size_t j = i, last_nl = SIZE_MAX, last_start = i;
        while (j < n) {
            size_t l;
            uint32_t c = cp_at(j, l);
            if (ct(c) != kWS) break;
            if (c == '\r' || c == '\n') last_nl = j;
            last_start = j;
            j += l;
        }
        if (last_nl != SIZE_MAX) return last_nl + 1;  // A5: \s*[\r\n]+ (backtracks to last newline)
        if (j == n) return j;                         // A6 at end of text
        if (last_start > i) return last_start;        // A6: leave the last space for the next piece
        return j;                                     // A7: single whitespace char
    }
};

// =============================================================================================
// Hash table: token bytes -> id (normal tokens only, i.e. tiktoken's mergeable ranks)
// =============================================================================================

inline uint64_t hash_bytes(const uint8_t* p, size_t n) {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ (n * 0xC2B2AE3D27D4EB4Full);
    while (n >= 8) {
        uint64_t w;
        std::memcpy(&w, p, 8);
        h = (h ^ w) * 0xFF51AFD7ED558CCDull;
        h ^= h >> 32;
        p += 8;
        n -= 8;
    }
    if (n) {
        uint64_t w = 0;
        std::memcpy(&w, p, n);
        h = (h ^ w) * 0xFF51AFD7ED558CCDull;
        h ^= h >> 32;
    }
    h *= 0xC4CEB9FE1A85EC53ull;
    h ^= h >> 29;
    return h;
}

}  // namespace

// =============================================================================================
// Tokenizer
// =============================================================================================

struct Tokenizer::Impl {
    int32_t n_vocab = 0;
    std::string arena;               // concatenated token bytes
    std::vector<uint32_t> offs;      // token i occupies arena[offs[i], offs[i+1])
    std::vector<uint8_t> is_ctrl;    // 1 for control/unused tokens
    std::vector<uint32_t> table;     // open addressing: id + 1, 0 = empty
    uint64_t mask = 0;
    int32_t byte_tok[256];
    std::unordered_map<std::string, int32_t> control_map;

    std::string_view bytes(int32_t id) const {
        return std::string_view(arena.data() + offs[id], offs[id + 1] - offs[id]);
    }

    // Id of the normal token with exactly these bytes, or -1.
    inline int32_t lookup(const uint8_t* p, size_t n) const {
        uint64_t h = hash_bytes(p, n) & mask;
        while (true) {
            uint32_t v = table[h];
            if (!v) return -1;
            int32_t id = int32_t(v - 1);
            size_t len = offs[id + 1] - offs[id];
            if (len == n && std::memcmp(arena.data() + offs[id], p, n) == 0) return id;
            h = (h + 1) & mask;
        }
    }

    void bpe(const uint8_t* p, size_t n, std::vector<int32_t>& out) const;
    void bpe_small(const uint8_t* p, size_t n, std::vector<int32_t>& out) const;
    void bpe_large(const uint8_t* p, size_t n, std::vector<int32_t>& out) const;
    void encode_valid(std::string_view text, std::vector<int32_t>& out) const;
};

// Byte-pair merge of one pre-token piece, exactly as tiktoken's CoreBPE: a piece that is itself
// a token is emitted directly; otherwise adjacent parts are merged repeatedly, always merging the
// pair whose concatenation has the lowest rank (= token id), leftmost first on ties.
void Tokenizer::Impl::bpe(const uint8_t* p, size_t n, std::vector<int32_t>& out) const {
    if (n == 1) { out.push_back(byte_tok[p[0]]); return; }
    int32_t whole = lookup(p, n);
    if (whole >= 0) { out.push_back(whole); return; }
    if (n <= 96) bpe_small(p, n, out);
    else bpe_large(p, n, out);
}

// Direct port of tiktoken's _byte_pair_merge (O(n^2), fastest for short pieces).
void Tokenizer::Impl::bpe_small(const uint8_t* p, size_t n, std::vector<int32_t>& out) const {
    constexpr uint32_t kMax = UINT32_MAX;
    uint32_t start[100], rank[100];
    size_t m = 0;  // number of entries (parts + sentinel)
    auto get_rank = [&](size_t a, size_t b) -> uint32_t {  // rank of p[a, b)
        int32_t id = lookup(p + a, b - a);
        return id < 0 ? kMax : uint32_t(id);
    };
    for (size_t i = 0; i + 1 < n; ++i) { start[m] = uint32_t(i); rank[m] = get_rank(i, i + 2); ++m; }
    start[m] = uint32_t(n - 1); rank[m] = kMax; ++m;
    start[m] = uint32_t(n); rank[m] = kMax; ++m;
    while (true) {
        uint32_t best = kMax;
        size_t bi = 0;
        for (size_t i = 0; i + 1 < m; ++i)
            if (rank[i] < best) { best = rank[i]; bi = i; }
        if (best == kMax) break;
        // Merge parts bi and bi+1; update the ranks of the merged part and its left neighbour.
        if (bi > 0) rank[bi - 1] = (bi + 2 < m) ? get_rank(start[bi - 1], start[bi + 2]) : kMax;
        rank[bi] = (bi + 3 < m) ? get_rank(start[bi], start[bi + 3]) : kMax;
        for (size_t k = bi + 1; k + 1 < m; ++k) { start[k] = start[k + 1]; rank[k] = rank[k + 1]; }
        --m;
    }
    for (size_t i = 0; i + 1 < m; ++i) {
        int32_t id = lookup(p + start[i], start[i + 1] - start[i]);
        if (id < 0) fatal("tokenizer: BPE produced a non-token part");
        out.push_back(id);
    }
}

// Same result as bpe_small in O(n log n): doubly linked parts + min-heap keyed by
// (rank, start offset). Stale heap entries are skipped lazily.
void Tokenizer::Impl::bpe_large(const uint8_t* p, size_t n, std::vector<int32_t>& out) const {
    constexpr uint32_t kMax = UINT32_MAX;
    constexpr uint32_t kNone = UINT32_MAX;
    // Parts are identified by their start offset; nxt/prv link live parts.
    std::vector<uint32_t> nxt(n + 1), prv(n + 1), rank(n + 1, kMax);
    for (size_t i = 0; i <= n; ++i) { nxt[i] = uint32_t(i + 1); prv[i] = i ? uint32_t(i - 1) : kNone; }
    auto pair_rank = [&](uint32_t a) -> uint32_t {  // rank of part a merged with its successor
        uint32_t b = nxt[a];
        if (b >= n) return kMax;
        uint32_t e = nxt[b];
        int32_t id = lookup(p + a, e - a);
        return id < 0 ? kMax : uint32_t(id);
    };
    using Entry = uint64_t;  // rank << 32 | start
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> heap;
    for (uint32_t i = 0; i + 1 < n; ++i) {
        rank[i] = pair_rank(i);
        if (rank[i] != kMax) heap.push((uint64_t(rank[i]) << 32) | i);
    }
    std::vector<uint8_t> alive(n, 1);
    while (!heap.empty()) {
        Entry e = heap.top();
        heap.pop();
        uint32_t r = uint32_t(e >> 32), a = uint32_t(e);
        if (!alive[a] || rank[a] != r) continue;  // stale
        uint32_t b = nxt[a];
        // Merge a and b.
        alive[b] = 0;
        nxt[a] = nxt[b];
        if (nxt[b] <= n) prv[nxt[b]] = a;
        rank[a] = pair_rank(a);
        if (rank[a] != kMax) heap.push((uint64_t(rank[a]) << 32) | a);
        if (prv[a] != kNone) {
            uint32_t q = prv[a];
            rank[q] = pair_rank(q);
            if (rank[q] != kMax) heap.push((uint64_t(rank[q]) << 32) | q);
        }
    }
    for (uint32_t a = 0; a < n; a = nxt[a]) {
        int32_t id = lookup(p + a, nxt[a] - a);
        if (id < 0) fatal("tokenizer: BPE produced a non-token part");
        out.push_back(id);
    }
}

void Tokenizer::Impl::encode_valid(std::string_view text, std::vector<int32_t>& out) const {
    Scanner sc{reinterpret_cast<const uint8_t*>(text.data()), text.size(), class_table()};
    size_t i = 0;
    while (i < sc.n) {
        size_t e = sc.next(i);
        bpe(sc.s + i, e - i, out);
        i = e;
    }
}

Tokenizer::Tokenizer() : impl_(std::make_unique<Impl>()) {}
Tokenizer::~Tokenizer() = default;

// GPT-2 byte-level alphabet (bytes_to_unicode): printable bytes map to themselves, the other
// bytes to U+0100 + k in byte order. Returns the inverse: code point -> byte, or -1.
static std::vector<int> unicode_to_byte() {
    std::vector<int> inv(512, -1);
    int k = 0;
    for (int b = 0; b < 256; ++b) {
        bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        if (printable) inv[b] = b;
        else inv[256 + k++] = b;
    }
    return inv;
}

std::unique_ptr<Tokenizer> Tokenizer::from_gguf(const GGUFFile& f, std::string* err) {
    auto fail = [&](const std::string& m) -> std::unique_ptr<Tokenizer> {
        if (err) *err = "tokenizer: " + m;
        return nullptr;
    };
    std::string model, pre;
    if (!f.get_str("tokenizer.ggml.model", model) || model != "gpt2")
        return fail("expected tokenizer.ggml.model = gpt2, got '" + model + "'");
    if (!f.get_str("tokenizer.ggml.pre", pre) || pre != "qwen4")
        return fail("expected tokenizer.ggml.pre = qwen4, got '" + pre + "'");
    std::vector<std::string_view> toks;
    std::vector<int64_t> types;
    if (!f.get_arr_strview("tokenizer.ggml.tokens", toks)) return fail("missing tokenizer.ggml.tokens");
    if (!f.get_arr_i64("tokenizer.ggml.token_type", types)) return fail("missing tokenizer.ggml.token_type");
    if (toks.size() != types.size() || toks.empty()) return fail("tokens/token_type size mismatch");

    std::unique_ptr<Tokenizer> t(new Tokenizer());
    Impl& im = *t->impl_;
    const size_t n = toks.size();
    im.n_vocab = int32_t(n);
    im.offs.resize(n + 1);
    im.is_ctrl.resize(n);
    const std::vector<int> inv = unicode_to_byte();
    size_t n_normal = 0;
    for (size_t i = 0; i < n; ++i) {
        im.offs[i] = uint32_t(im.arena.size());
        std::string_view s = toks[i];
        if (types[i] == 1) {
            // Normal token: GPT-2 byte-level spelling -> raw bytes.
            const uint8_t* p = reinterpret_cast<const uint8_t*>(s.data());
            size_t j = 0;
            while (j < s.size()) {
                size_t len = utf8_seq(p + j, s.size() - j, nullptr, nullptr);
                uint32_t cp = len ? utf8_cp(p + j, len) : 0xFFFFFFFF;
                if (!len || cp >= inv.size() || inv[cp] < 0)
                    return fail("token " + std::to_string(i) + " is not in byte-level spelling");
                im.arena += char(inv[cp]);
                j += len;
            }
            if (im.arena.size() == im.offs[i]) return fail("empty token " + std::to_string(i));
            ++n_normal;
        } else {
            // Control (3) or unused (5) token. Unused slots are named "[PADn]" in the GGUF but
            // "<|reserved_token_n|>" by the reference tokenizer (and that is what it decodes to).
            im.is_ctrl[i] = 1;
            std::string lit(s);
            if (types[i] == 5) lit = "<|reserved_token_" + std::to_string(i) + "|>";
            im.arena += lit;
            im.control_map.emplace(lit, int32_t(i));
            if (lit != s) im.control_map.emplace(std::string(s), int32_t(i));
        }
    }
    im.offs[n] = uint32_t(im.arena.size());

    size_t cap = 1;
    while (cap < n_normal * 2) cap <<= 1;
    im.table.assign(cap, 0);
    im.mask = cap - 1;
    for (size_t i = 0; i < n; ++i) {
        if (im.is_ctrl[i]) continue;
        std::string_view b = im.bytes(int32_t(i));
        const uint8_t* p = reinterpret_cast<const uint8_t*>(b.data());
        if (im.lookup(p, b.size()) >= 0) return fail("duplicate token bytes at id " + std::to_string(i));
        uint64_t h = hash_bytes(p, b.size()) & im.mask;
        while (im.table[h]) h = (h + 1) & im.mask;
        im.table[h] = uint32_t(i + 1);
    }
    for (int b = 0; b < 256; ++b) {
        uint8_t c = uint8_t(b);
        im.byte_tok[b] = im.lookup(&c, 1);
        if (im.byte_tok[b] < 0) return fail("vocabulary lacks single-byte token " + std::to_string(b));
    }
    for (const char* need : {"<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>",
                             "<tool_call>", "</tool_call>"})
        if (!im.control_map.count(need)) return fail(std::string("missing control token ") + need);
    class_table();  // build the Unicode table now rather than on the first encode
    return t;
}

int32_t Tokenizer::n_vocab() const { return impl_->n_vocab; }

void Tokenizer::encode_text(std::string_view text, std::vector<int32_t>& out) const {
    // Reserve only for big inputs: exact reserves on many small appends would be quadratic.
    if (text.size() > (1u << 16) && out.capacity() - out.size() < text.size() / 3)
        out.reserve(out.size() + text.size() / 3);
    // The reference operates on Python str; invalid UTF-8 is converted the conventional way
    // (U+FFFD per maximal ill-formed subpart, like bytes.decode("utf-8", "replace")).
    if (utf8_valid(text)) impl_->encode_valid(text, out);
    else impl_->encode_valid(utf8_sanitize(text), out);
}

std::string_view Tokenizer::token_bytes(int32_t id) const {
    if (id < 0 || id >= impl_->n_vocab) return {};
    return impl_->bytes(id);
}

bool Tokenizer::is_control(int32_t id) const {
    return id >= 0 && id < impl_->n_vocab && impl_->is_ctrl[id];
}

int32_t Tokenizer::control_id(std::string_view literal) const {
    auto it = impl_->control_map.find(std::string(literal));
    return it == impl_->control_map.end() ? -1 : it->second;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids, bool render_control) const {
    std::string out;
    for (int32_t id : ids) {
        if (id < 0 || id >= impl_->n_vocab) continue;
        if (impl_->is_ctrl[id] && !render_control) continue;
        out += impl_->bytes(id);
    }
    return out;
}

// Encodes protocol scaffolding text in which control-token spellings are recognised
// (tiktoken encode(..., allowed_special="all")): control literals become their ids, the text
// between them is encoded ordinarily, each stretch separately.
// Every control spelling has the form "<...>" with a single '>', so a candidate is the text
// from a '<' up to the next '>'.
static void encode_scaffold(const Tokenizer& tok, std::string_view text, std::vector<int32_t>& out) {
    size_t i = 0, plain = 0;
    while (i < text.size()) {
        int32_t hit = -1;
        size_t hit_len = 0;
        if (text[i] == '<') {
            size_t close = text.find('>', i + 1);
            if (close != std::string_view::npos) {
                hit_len = close + 1 - i;
                hit = tok.control_id(text.substr(i, hit_len));
            }
        }
        if (hit < 0) { ++i; continue; }
        if (i > plain) tok.encode_text(text.substr(plain, i - plain), out);
        out.push_back(hit);
        i += hit_len;
        plain = i;
    }
    if (plain < text.size()) tok.encode_text(text.substr(plain), out);
}

// =============================================================================================
// Utf8Stream
// =============================================================================================

std::string Utf8Stream::push(std::string_view bytes) {
    pending_.append(bytes.data(), bytes.size());
    std::string out;
    const uint8_t* s = reinterpret_cast<const uint8_t*>(pending_.data());
    size_t n = pending_.size(), i = 0;
    while (i < n) {
        bool incomplete = false;
        size_t bad = 1;
        size_t len = utf8_seq(s + i, n - i, &incomplete, &bad);
        if (len) { out.append(pending_, i, len); i += len; continue; }
        if (incomplete) break;  // valid prefix of a sequence: wait for more bytes
        out += kReplacement;    // certainly invalid: replace the maximal subpart
        i += bad;
    }
    pending_.erase(0, i);
    return out;
}

std::string Utf8Stream::flush() {
    std::string r;
    r.swap(pending_);
    return r;
}

// =============================================================================================
// Minimal JSON with Python json-module semantics (json.loads / json.dumps(ensure_ascii=False))
// =============================================================================================
namespace {
namespace pyjson {

struct Value {
    enum Type { Null, Bool, Int, Float, Str, Arr, Obj } type = Null;
    bool b = false;
    double d = 0;
    std::string s;  // Int: canonical decimal text; Str: UTF-8 text
    std::vector<Value> arr;
    std::vector<std::pair<std::string, Value>> obj;  // insertion order (Python dict)
};

// json.loads: strict (no control characters in strings), accepts NaN/Infinity/-Infinity,
// duplicate keys keep the first position with the last value.
class Parser {
public:
    explicit Parser(std::string_view s) : s_(s) {}
    bool parse(Value& out) {
        ws();
        if (!value(out, 0)) return false;
        ws();
        return i_ == s_.size();
    }

private:
    std::string_view s_;
    size_t i_ = 0;

    void ws() { while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\n' || s_[i_] == '\r')) ++i_; }
    bool lit(std::string_view w) {
        if (s_.compare(i_, w.size(), w) == 0) { i_ += w.size(); return true; }
        return false;
    }
    bool value(Value& v, int depth) {
        if (depth > 900 || i_ >= s_.size()) return false;
        char c = s_[i_];
        if (c == '"') { v.type = Value::Str; return string(v.s); }
        if (c == '{') return object(v, depth);
        if (c == '[') return array(v, depth);
        if (lit("null")) { v.type = Value::Null; return true; }
        if (lit("true")) { v.type = Value::Bool; v.b = true; return true; }
        if (lit("false")) { v.type = Value::Bool; v.b = false; return true; }
        if (lit("NaN")) { v.type = Value::Float; v.d = NAN; return true; }
        if (lit("Infinity")) { v.type = Value::Float; v.d = INFINITY; return true; }
        if (lit("-Infinity")) { v.type = Value::Float; v.d = -INFINITY; return true; }
        return number(v);
    }
    static bool digit(char c) { return c >= '0' && c <= '9'; }
    // -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][-+]?[0-9]+)?
    bool number(Value& v) {
        size_t st = i_, j = i_;
        if (j < s_.size() && s_[j] == '-') ++j;
        if (j >= s_.size() || !digit(s_[j])) return false;
        if (s_[j] == '0') ++j;
        else while (j < s_.size() && digit(s_[j])) ++j;
        size_t int_end = j;
        bool is_float = false;
        if (j + 1 < s_.size() && s_[j] == '.' && digit(s_[j + 1])) {
            j += 2;
            while (j < s_.size() && digit(s_[j])) ++j;
            is_float = true;
        }
        if (j < s_.size() && (s_[j] == 'e' || s_[j] == 'E')) {
            size_t k = j + 1;
            if (k < s_.size() && (s_[k] == '+' || s_[k] == '-')) ++k;
            if (k < s_.size() && digit(s_[k])) {
                while (k < s_.size() && digit(s_[k])) ++k;
                j = k;
                is_float = true;
            }
        }
        i_ = j;
        if (is_float) {
            std::string t(s_.substr(st, j - st));
            v.type = Value::Float;
            v.d = std::strtod(t.c_str(), nullptr);  // correctly rounded, overflow -> inf
        } else {
            v.type = Value::Int;
            v.s = std::string(s_.substr(st, int_end - st));
            if (v.s == "-0") v.s = "0";  // Python int("-0") == 0
        }
        return true;
    }
    static int hexval(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }
    bool hex4(size_t at, uint32_t& u) const {
        if (at + 4 > s_.size()) return false;
        u = 0;
        for (size_t k = 0; k < 4; ++k) {
            int h = hexval(s_[at + k]);
            if (h < 0) return false;
            u = (u << 4) | uint32_t(h);
        }
        return true;
    }
    bool string(std::string& out) {
        ++i_;  // opening quote
        out.clear();
        while (true) {
            if (i_ >= s_.size()) return false;
            unsigned char c = static_cast<unsigned char>(s_[i_]);
            if (c == '"') { ++i_; return true; }
            if (c < 0x20) return false;  // strict mode: raw control characters are invalid
            if (c != '\\') { out += char(c); ++i_; continue; }
            if (i_ + 1 >= s_.size()) return false;
            char e = s_[i_ + 1];
            i_ += 2;
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    uint32_t u;
                    if (!hex4(i_, u)) return false;
                    i_ += 4;
                    if (u >= 0xD800 && u <= 0xDBFF && i_ + 1 < s_.size() && s_[i_] == '\\' && s_[i_ + 1] == 'u') {
                        uint32_t lo;
                        if (hex4(i_ + 2, lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                            u = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00);
                            i_ += 6;
                        }
                    }
                    // A lone surrogate is kept by Python, and becomes U+FFFD when tiktoken
                    // encodes it; we store U+FFFD directly.
                    if (u >= 0xD800 && u <= 0xDFFF) u = 0xFFFD;
                    utf8_append(out, u);
                    break;
                }
                default: return false;
            }
        }
    }
    bool array(Value& v, int depth) {
        ++i_;
        v.type = Value::Arr;
        ws();
        if (i_ < s_.size() && s_[i_] == ']') { ++i_; return true; }
        while (true) {
            ws();
            Value e;
            if (!value(e, depth + 1)) return false;
            v.arr.push_back(std::move(e));
            ws();
            if (i_ >= s_.size()) return false;
            if (s_[i_] == ',') { ++i_; continue; }
            if (s_[i_] == ']') { ++i_; return true; }
            return false;
        }
    }
    bool object(Value& v, int depth) {
        ++i_;
        v.type = Value::Obj;
        ws();
        if (i_ < s_.size() && s_[i_] == '}') { ++i_; return true; }
        while (true) {
            ws();
            if (i_ >= s_.size() || s_[i_] != '"') return false;
            std::string key;
            if (!string(key)) return false;
            ws();
            if (i_ >= s_.size() || s_[i_] != ':') return false;
            ++i_;
            ws();
            Value e;
            if (!value(e, depth + 1)) return false;
            auto it = std::find_if(v.obj.begin(), v.obj.end(), [&](const auto& kv) { return kv.first == key; });
            if (it != v.obj.end()) it->second = std::move(e);
            else v.obj.emplace_back(std::move(key), std::move(e));
            ws();
            if (i_ >= s_.size()) return false;
            if (s_[i_] == ',') { ++i_; continue; }
            if (s_[i_] == '}') { ++i_; return true; }
            return false;
        }
    }
};

bool parse(std::string_view s, Value& out) { return Parser(s).parse(out); }

// Python repr(float): shortest round-trip digits; fixed notation for 1e-4 <= |x| < 1e16,
// otherwise d.ddde+XX with at least two exponent digits.
std::string float_repr(double d) {
    if (std::isnan(d)) return "NaN";
    if (std::isinf(d)) return d > 0 ? "Infinity" : "-Infinity";
    if (d == 0) return std::signbit(d) ? "-0.0" : "0.0";
    char buf[64];
    auto r = std::to_chars(buf, buf + sizeof buf, d, std::chars_format::scientific);
    std::string sci(buf, r.ptr);
    std::string out;
    size_t p = 0;
    if (sci[0] == '-') { out = "-"; p = 1; }
    size_t epos = sci.find('e');
    std::string digits;
    for (size_t k = p; k < epos; ++k)
        if (sci[k] != '.') digits += sci[k];
    while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
    int exp10 = std::atoi(sci.c_str() + epos + 1);
    int decpt = exp10 + 1;
    if (exp10 >= -4 && exp10 < 16) {
        if (decpt <= 0) out += "0." + std::string(size_t(-decpt), '0') + digits;
        else if (size_t(decpt) >= digits.size()) out += digits + std::string(decpt - digits.size(), '0') + ".0";
        else out += digits.substr(0, decpt) + "." + digits.substr(decpt);
    } else {
        out += digits.substr(0, 1);
        if (digits.size() > 1) out += "." + digits.substr(1);
        char eb[16];
        std::snprintf(eb, sizeof eb, "e%c%02d", exp10 < 0 ? '-' : '+', std::abs(exp10));
        out += eb;
    }
    return out;
}

// json.dumps string escaping with ensure_ascii=False.
void dump_string(std::string& out, std::string_view s) {
    out += '"';
    for (char ch : s) {
        unsigned char c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                if (c < 0x20) {
                    char b[8];
                    std::snprintf(b, sizeof b, "\\u%04x", c);
                    out += b;
                } else {
                    out += ch;
                }
        }
    }
    out += '"';
}

// json.dumps(v, ensure_ascii=False) with the default separators (", ", ": ").
void dump(std::string& out, const Value& v) {
    switch (v.type) {
        case Value::Null: out += "null"; break;
        case Value::Bool: out += v.b ? "true" : "false"; break;
        case Value::Int: out += v.s; break;
        case Value::Float: out += float_repr(v.d); break;
        case Value::Str: dump_string(out, v.s); break;
        case Value::Arr:
            out += '[';
            for (size_t k = 0; k < v.arr.size(); ++k) {
                if (k) out += ", ";
                dump(out, v.arr[k]);
            }
            out += ']';
            break;
        case Value::Obj:
            out += '{';
            for (size_t k = 0; k < v.obj.size(); ++k) {
                if (k) out += ", ";
                dump_string(out, v.obj[k].first);
                out += ": ";
                dump(out, v.obj[k].second);
            }
            out += '}';
            break;
    }
}

std::string dumps(const Value& v) {
    std::string s;
    dump(s, v);
    return s;
}

// Python truthiness of a parsed JSON value (`if not tools`).
bool truthy(const Value& v) {
    switch (v.type) {
        case Value::Null: return false;
        case Value::Bool: return v.b;
        case Value::Int: return v.s != "0";
        case Value::Float: return v.d != 0;
        case Value::Str: return !v.s.empty();
        case Value::Arr: return !v.arr.empty();
        case Value::Obj: return !v.obj.empty();
    }
    return false;
}

const Value* get(const Value& o, std::string_view key) {
    if (o.type != Value::Obj) return nullptr;
    for (const auto& kv : o.obj)
        if (kv.first == key) return &kv.second;
    return nullptr;
}

}  // namespace pyjson
}  // namespace

// =============================================================================================
// Chat encoding (port of Qwen4ChatEncoder.encode for text-only conversations)
// =============================================================================================
namespace {

// One chunk of the rendered conversation: `special` = control spellings are recognised
// (protocol scaffolding); otherwise the text is data and can never yield control tokens.
// Segment boundaries are hard tokenization boundaries, exactly as in the reference.
struct Segment {
    std::string text;
    bool special;
};

class ChatRenderer {
public:
    std::vector<Segment> segs;

    void sp(std::string_view t) { if (!t.empty()) segs.push_back({std::string(t), true}); }
    void dt(std::string_view t) { if (!t.empty()) segs.push_back({std::string(t), false}); }

    // _normalize_arguments with strict_arguments = True: ordered (key, value) pairs.
    static std::vector<std::pair<std::string, pyjson::Value>> normalize_arguments(const std::string& args) {
        std::vector<std::pair<std::string, pyjson::Value>> pairs;
        std::string_view s = py_strip(args);
        if (s.empty()) return pairs;
        pyjson::Value v;
        if (!pyjson::parse(s, v)) throw std::invalid_argument("tool arguments not valid JSON: " + args);
        if (v.type == pyjson::Value::Obj) return v.obj;
        if (v.type == pyjson::Value::Arr) {
            for (auto& item : v.arr) {
                if (item.type != pyjson::Value::Obj)
                    throw std::invalid_argument("list argument element must be dict");
                for (auto& kv : item.obj) pairs.push_back(kv);
            }
            return pairs;
        }
        throw std::invalid_argument("unsupported arguments type");
    }

    // _as_text: strings verbatim, anything else json.dumps(ensure_ascii=False).
    static std::string as_text(const pyjson::Value& v) {
        return v.type == pyjson::Value::Str ? v.s : pyjson::dumps(v);
    }

    void tool_call(const ToolCall& tc) {
        auto pairs = normalize_arguments(tc.arguments_json);
        // The whole <function=...> body is one data segment between the control tokens.
        std::string body = "<function=" + tc.name + ">\n";
        for (const auto& [k, v] : pairs) body += "<parameter=" + k + ">\n" + as_text(v) + "\n</parameter>\n";
        body += "</function>\n";
        sp("<tool_call>\n");
        dt(body);
        sp("</tool_call>");
    }

    void tools_block(const std::vector<pyjson::Value>& tools) {
        sp("# Tools\n\n"
           "You may call one or more functions to assist with the user query.\n\n"
           "You are provided with function signatures within <tools></tools> XML tags:\n"
           "<tools>\n");
        for (const auto& t : tools) {
            dt(pyjson::dumps(t));
            sp("\n");
        }
        sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        sp("<tool_call>\n");
        dt("<function={function-name}>\n"
           "<parameter={parameter-name}>\n"
           "{parameter-value}\n"
           "</parameter>\n"
           "</function>\n");
        sp("</tool_call>");
    }

    void system(const ChatMessage& m, const std::vector<pyjson::Value>* tools) {
        sp("<|im_start|>system\n");
        dt(m.content);
        if (tools && !tools->empty()) {
            if (!m.content.empty()) sp("\n\n");
            tools_block(*tools);
        }
        sp("<|im_end|>\n");
    }
    void user(const ChatMessage& m) {
        sp("<|im_start|>user\n");
        dt(m.content);
        sp("<|im_end|>\n");
    }
    void tool(const ChatMessage& m) {
        sp("<|im_start|>tool\n");
        dt(m.content);
        sp("\n<|im_end|>\n");  // tool_call_id is not rendered
    }
    void assistant(const ChatMessage& m) {
        sp("<|im_start|>assistant\n");
        // Every historical assistant turn has exactly one tight think block; content and
        // reasoning are stripped of outer whitespace (Python str.strip()).
        sp("<think>");
        dt(py_strip(m.reasoning_content));
        sp("</think>");
        dt(py_strip(m.content));
        for (const auto& tc : m.tool_calls) tool_call(tc);
        sp("<|im_end|>");
        sp("\n");
    }
};

// _normalize_tools on the parsed tools JSON.
std::vector<pyjson::Value> normalize_tools(const std::string& tools_json) {
    std::vector<pyjson::Value> out;
    if (py_strip(tools_json).empty()) return out;
    pyjson::Value v;
    if (!pyjson::parse(tools_json, v)) throw std::invalid_argument("tools_json is not valid JSON");
    if (!pyjson::truthy(v)) return out;
    if (v.type != pyjson::Value::Arr) throw std::invalid_argument("tools_json must be a JSON array");
    for (auto& t : v.arr) {
        if (t.type != pyjson::Value::Obj) throw std::invalid_argument("unsupported tool spec: " + pyjson::dumps(t));
        const pyjson::Value* type = pyjson::get(t, "type");
        const pyjson::Value* fn = pyjson::get(t, "function");
        if (type && type->type == pyjson::Value::Str && type->s == "function" && fn) {
            out.push_back(t);
            continue;
        }
        pyjson::Value w;
        w.type = pyjson::Value::Obj;
        pyjson::Value ty;
        ty.type = pyjson::Value::Str;
        ty.s = "function";
        w.obj.emplace_back("type", ty);
        w.obj.emplace_back("function", fn ? *fn : t);  // {"function": ...} or a bare schema
        out.push_back(std::move(w));
    }
    return out;
}

// _reorder_tool_results: each run of consecutive tool messages is sorted into the order of the
// preceding assistant's tool_calls (matched by tool_call_id == id) if every message of the run
// matches; otherwise the run keeps its order. Empty ids count as absent.
std::vector<ChatMessage> reorder_tool_results(const std::vector<ChatMessage>& msgs) {
    std::vector<ChatMessage> out;
    std::unordered_map<std::string, int> id_index;  // call id -> 1-based position
    size_t i = 0, n = msgs.size();
    while (i < n) {
        const ChatMessage& m = msgs[i];
        if (m.role == "assistant") {
            id_index.clear();
            int pos = 0;
            for (const auto& tc : m.tool_calls) {
                ++pos;
                if (!tc.id.empty()) id_index.emplace(tc.id, pos);  // first occurrence wins
            }
        }
        if (m.role != "tool") { out.push_back(m); ++i; continue; }
        std::vector<std::pair<int, size_t>> run;  // (position, index in msgs)
        bool unresolved = false;
        while (i < n && msgs[i].role == "tool") {
            auto it = msgs[i].tool_call_id.empty() ? id_index.end() : id_index.find(msgs[i].tool_call_id);
            if (it == id_index.end()) unresolved = true;
            run.emplace_back(it == id_index.end() ? 0 : it->second, i);
            ++i;
        }
        if (!unresolved) std::stable_sort(run.begin(), run.end(), [](auto& a, auto& b) { return a.first < b.first; });
        for (auto& r : run) out.push_back(msgs[r.second]);
    }
    return out;
}

}  // namespace

std::vector<int32_t> encode_chat(const Tokenizer& tok, const std::vector<ChatMessage>& messages,
                                 const ChatOptions& opt) {
    // normalize_thinking_controls (enable_thinking = None): "" means None -> "high".
    std::string effort = opt.reasoning_effort.empty() ? "high" : opt.reasoning_effort;
    if (effort != "xhigh" && effort != "high" && effort != "low" && effort != "off")
        throw std::invalid_argument("unsupported reasoning_effort value: " + opt.reasoning_effort);

    // normalize_messages.
    std::vector<ChatMessage> msgs = messages;
    for (auto& m : msgs) {
        if (m.role == "developer") m.role = "system";
        if (m.role != "system" && m.role != "user" && m.role != "assistant" && m.role != "tool")
            throw std::invalid_argument("unsupported message role: " + m.role);
    }
    if (!opt.preserve_thinking) {
        // Drop reasoning of assistant turns before the last user turn (none: keep all).
        long last_user = -1;
        for (long k = long(msgs.size()) - 1; k >= 0; --k)
            if (msgs[k].role == "user") { last_user = k; break; }
        for (long k = 0; k < last_user; ++k)
            if (msgs[k].role == "assistant") msgs[k].reasoning_content.clear();
    }
    msgs = reorder_tool_results(msgs);
    const std::vector<pyjson::Value> tools = normalize_tools(opt.tools_json);

    // The reasoning-effort instruction is always the first system turn; the tools block (if
    // any) is appended to it.
    ChatMessage effort_msg;
    effort_msg.role = "system";
    effort_msg.content = "Reasoning effort is set to " + effort + ".";
    msgs.insert(msgs.begin(), effort_msg);

    ChatRenderer r;
    for (size_t k = 0; k < msgs.size(); ++k) {
        const ChatMessage& m = msgs[k];
        if (m.role == "system") r.system(m, k == 0 ? &tools : nullptr);
        else if (m.role == "user") r.user(m);
        else if (m.role == "assistant") r.assistant(m);
        else r.tool(m);
    }
    if (opt.add_generation_prompt) {
        // Generation always starts inside a think block; with effort "off" it is prefilled empty.
        r.sp("<|im_start|>assistant\n");
        r.sp("<think>");
        if (effort == "off") r.sp("</think>");
    }

    std::vector<int32_t> ids;
    for (const auto& s : r.segs) {
        if (s.special) encode_scaffold(tok, s.text, ids);
        else tok.encode_text(s.text, ids);
    }
    return ids;
}

// =============================================================================================
// Response parsing (streaming port of parse_assistant_response_ids)
// =============================================================================================
namespace {

inline bool starts_at(std::string_view s, size_t at, std::string_view w) {
    return at <= s.size() && s.compare(at, w.size(), w) == 0;
}

// Length of "\r?\n" at s[at] (greedy \r), 0 if absent.
inline size_t newline_at(std::string_view s, size_t at) {
    if (starts_at(s, at, "\r\n")) return 2;
    if (starts_at(s, at, "\n")) return 1;
    return 0;
}

// _TOOLCALL_RE.fullmatch("<tool_call>" + inner + "</tool_call>"):
//   <tool_call>\r?\n<function=(name.*?)>\r?\n(body.*?)</function>\r?\n</tool_call>   (DOTALL)
bool match_tool_call(std::string_view s, std::string& name, std::string_view& body) {
    size_t p = newline_at(s, 0);
    if (!p || !starts_at(s, p, "<function=")) return false;
    p += 10;
    size_t suffix;  // start of the trailing "</function>\r?\n"
    if (s.size() >= 13 && s.substr(s.size() - 13) == "</function>\r\n") suffix = s.size() - 13;
    else if (s.size() >= 12 && s.substr(s.size() - 12) == "</function>\n") suffix = s.size() - 12;
    else return false;
    for (size_t q = p; q < s.size(); ++q) {  // lazy name: first '>' + newline that fits
        if (s[q] != '>') continue;
        size_t nl = newline_at(s, q + 1);
        if (!nl || q + 1 + nl > suffix) continue;
        name = std::string(s.substr(p, q - p));
        body = s.substr(q + 1 + nl, suffix - (q + 1 + nl));
        return true;
    }
    return false;
}

// _PARAMETER_RE.finditer(body):  (?:^|\r?\n)<parameter=(key.*?)>\r?\n(value.*?)\r?\n</parameter>
std::vector<std::pair<std::string, std::string>> match_parameters(std::string_view b) {
    std::vector<std::pair<std::string, std::string>> out;
    // Earliest "\r?\n</parameter>" at or after v: returns its start and length.
    auto terminator = [&](size_t v, size_t& len) -> size_t {
        for (size_t t = v; t < b.size(); ++t) {
            if (b[t] == '\r' && starts_at(b, t + 1, "\n</parameter>")) { len = 14; return t; }
            if (b[t] == '\n' && starts_at(b, t + 1, "</parameter>")) { len = 13; return t; }
        }
        return std::string_view::npos;
    };
    auto try_at = [&](size_t k, size_t& end) -> bool {  // k = position of "<parameter="
        if (!starts_at(b, k, "<parameter=")) return false;
        size_t kk = k + 11;
        for (size_t q = kk; q < b.size(); ++q) {  // lazy key
            if (b[q] != '>') continue;
            size_t nl = newline_at(b, q + 1);
            if (!nl) continue;
            size_t v = q + 1 + nl, tlen = 0;
            size_t t = terminator(v, tlen);
            if (t == std::string_view::npos) return false;  // no later key choice can succeed
            out.emplace_back(std::string(b.substr(kk, q - kk)), std::string(b.substr(v, t - v)));
            end = t + tlen;
            return true;
        }
        return false;
    };
    size_t pos = 0;
    while (pos <= b.size()) {
        size_t end = 0;
        bool ok = false;
        if (pos == 0) ok = try_at(0, end);  // the ^ alternative
        if (!ok) {
            size_t nl = newline_at(b, pos);
            if (nl) ok = try_at(pos + nl, end);
        }
        if (ok) pos = end;
        else ++pos;
    }
    return out;
}

// Builds a ToolCall from the decoded text between <tool_call> and </tool_call>.
bool parse_tool_call(std::string_view raw, ToolCall& out) {
    std::string text = utf8_valid(raw) ? std::string(raw) : utf8_sanitize(raw);
    std::string name;
    std::string_view body;
    if (!match_tool_call(text, name, body)) return false;
    pyjson::Value args;
    args.type = pyjson::Value::Obj;
    for (auto& [k, v] : match_parameters(body)) {
        pyjson::Value val;
        if (!pyjson::parse(v, val)) {  // not JSON: keep the raw string
            val = pyjson::Value();
            val.type = pyjson::Value::Str;
            val.s = v;
        }
        auto it = std::find_if(args.obj.begin(), args.obj.end(), [&](const auto& kv) { return kv.first == k; });
        if (it != args.obj.end()) it->second = std::move(val);
        else args.obj.emplace_back(k, std::move(val));
    }
    out.id.clear();
    out.name = std::move(name);
    out.arguments_json = pyjson::dumps(args);
    return true;
}

}  // namespace

ResponseParser::ResponseParser(const Tokenizer& tok, bool prompt_ends_in_think)
    : tok_(tok), in_think_(prompt_ends_in_think), started_(prompt_ends_in_think) {
    think_open_ = tok.control_id("<think>");
    think_close_ = tok.control_id("</think>");
    tool_open_ = tok.control_id("<tool_call>");
    tool_close_ = tok.control_id("</tool_call>");
    im_end_ = tok.control_id("<|im_end|>");
    eot_ = tok.control_id("<|endoftext|>");
}

// Completes the pending UTF-8 of the current channel: an incomplete trailing sequence becomes
// one U+FFFD, as Python's decode(errors="replace") does at the end of a block.
std::string ResponseParser::finish_utf8() {
    return utf8_.flush().empty() ? std::string() : std::string(kReplacement);
}

// Ends the stream: pending bytes of the open channel are completed into that channel.
ResponseParser::Piece ResponseParser::close_stream(Kind kind) {
    Piece piece;
    piece.text = finish_utf8();
    if (in_think_) { reasoning_ += piece.text; if (kind == Kind::None) kind = Kind::Reasoning; }
    else if (!in_tool_ && !after_tool_) { content_ += piece.text; if (kind == Kind::None) kind = Kind::Content; }
    piece.kind = kind;
    done_ = true;
    return piece;
}

ResponseParser::Piece ResponseParser::finish() {
    if (done_) return Piece();
    return close_stream(Kind::None);
}

ResponseParser::Piece ResponseParser::push(int32_t id) {
    Piece piece;
    if (done_) return piece;
    const bool first = !started_;
    started_ = true;

    // End of turn. The reference parser only truncates at <|im_end|> (it would decode
    // <|endoftext|> as literal text), but generation stops at either (generation_config
    // eos_token_id = [<|im_end|>, <|endoftext|>]), so both end the turn here.
    if (id == im_end_ || id == eot_) return close_stream(Kind::End);
    if (first && id == think_open_) {  // ids[0] == <think>: a reasoning block opens
        in_think_ = true;
        piece.kind = Kind::Reasoning;
        return piece;
    }
    if (in_think_) {
        piece.kind = Kind::Reasoning;
        if (id == think_close_) {
            in_think_ = false;
            piece.text = finish_utf8();
        } else {
            piece.text = utf8_.push(tok_.token_bytes(id));  // other control tokens: literal text
        }
        reasoning_ += piece.text;
        return piece;
    }
    if (in_tool_) {
        piece.kind = Kind::ToolCall;
        if (id == tool_close_) {
            ToolCall tc;
            if (parse_tool_call(tool_buf_, tc)) tool_calls_.push_back(std::move(tc));
            tool_buf_.clear();
            in_tool_ = false;
        } else {
            tool_buf_ += tok_.token_bytes(id);
        }
        return piece;
    }
    if (id == tool_open_) {
        // Content ends at the first <tool_call>; anything between or after calls is dropped.
        piece.kind = after_tool_ ? Kind::ToolCall : Kind::Content;
        if (!after_tool_) {
            piece.text = finish_utf8();
            content_ += piece.text;
        }
        in_tool_ = true;
        after_tool_ = true;
        return piece;
    }
    if (after_tool_) return piece;  // Kind::None
    piece.kind = Kind::Content;
    piece.text = utf8_.push(tok_.token_bytes(id));
    content_ += piece.text;
    return piece;
}

}  // namespace q4
