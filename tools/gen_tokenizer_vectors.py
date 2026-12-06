#!/usr/bin/env python3
"""Generate tests/data/tokenizer_vectors.json by running the official Qwen4 reference.

The reference is the vendor's encoding_qwen4.py (chat protocol + response parser, imported
directly from its file) and the tokenization of tokenization_qwen4.py, replicated here with
`tiktoken` only (tokenization_qwen4.py itself imports transformers; we read its `pat_str` and
reserved-token count from its source with `ast` and mirror its ~10 lines of tokenizer setup:
`tokenize_segment` and `decode`).

It also verifies, as required by the engine, that the vocabulary stored in the GGUF file is
exactly the reference vocabulary: for every normal token, the bytes recovered from the GGUF
GPT-2 byte-level spelling equal the tiktoken.model entry whose rank equals the token id, and
the control-token spellings match the reference special tokens.

Usage:
  python -I tools/gen_tokenizer_vectors.py --ref-dir DIR_WITH_encoding_qwen4.py \
      --vocab tiktoken.model --gguf MODEL.gguf --out tests/data/tokenizer_vectors.json
Requires: tiktoken.
"""

from __future__ import annotations

import argparse
import ast
import base64
import glob
import importlib.util
import json
import mmap
import os
import random
import struct
import sys
import sysconfig
import unicodedata

import tiktoken

N_VOCAB = 248320

# ---------------------------------------------------------------------------------------------
# Reference tokenizer (mirror of tokenization_qwen4.Qwen4Tokenizer's tokenization methods)
# ---------------------------------------------------------------------------------------------


def read_class_attrs(path: str) -> dict:
    """Read literal class attributes (pat_str, num_reserved_special_tokens) of Qwen4Tokenizer."""
    tree = ast.parse(open(path, encoding="utf-8").read())
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Qwen4Tokenizer":
            out = {}
            for st in node.body:
                if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(
                    st.targets[0], ast.Name
                ):
                    try:
                        out[st.targets[0].id] = ast.literal_eval(st.value)
                    except ValueError:
                        pass
            return out
    raise SystemExit("Qwen4Tokenizer class not found")


def load_tiktoken_bpe_file(path: str) -> dict[bytes, int]:
    """Same parsing as tiktoken.load.load_tiktoken_bpe (without its download cache)."""
    with open(path, "rb") as f:
        contents = f.read()
    return {
        base64.b64decode(token): int(rank)
        for token, rank in (line.split() for line in contents.splitlines() if line)
    }


class RefTokenizer:
    """Mirrors Qwen4Tokenizer.__init__ (vocab/special-token setup), tokenize_segment, decode."""

    def __init__(self, ref_dir: str, vocab_file: str):
        attrs = read_class_attrs(os.path.join(ref_dir, "tokenization_qwen4.py"))
        self.pat_str = attrs["pat_str"]
        n_reserved = attrs["num_reserved_special_tokens"]
        cfg = json.load(open(os.path.join(ref_dir, "tokenizer_config.json"), encoding="utf-8"))
        assert cfg["pretokenize_regex"] == self.pat_str, "pat_str differs from tokenizer_config"
        known = {int(k): v["content"] for k, v in cfg["added_tokens_decoder"].items()}
        self.mergeable_ranks = load_tiktoken_bpe_file(vocab_file)
        self.num_base_tokens = len(self.mergeable_ranks)
        first_special = self.num_base_tokens
        self.special_tokens = {
            known.get(i, f"<|reserved_token_{i}|>"): i
            for i in range(first_special, first_special + n_reserved)
        }
        self.model = tiktoken.Encoding(
            name=os.path.basename(vocab_file),
            pat_str=self.pat_str,
            mergeable_ranks=self.mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        assert self.model.n_vocab == N_VOCAB

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        if allow_special:
            return self.model.encode(text, allowed_special="all")
        return self.model.encode(text, disallowed_special=())

    def decode(self, token_ids, **kwargs) -> str:
        values = [token_ids] if isinstance(token_ids, int) else token_ids
        return self.model.decode(values)


def load_encoding_module(ref_dir: str):
    path = os.path.join(ref_dir, "encoding_qwen4.py")
    spec = importlib.util.spec_from_file_location("encoding_qwen4", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["encoding_qwen4"] = mod  # needed by dataclasses
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------------------------
# GGUF vocabulary verification
# ---------------------------------------------------------------------------------------------


def read_gguf_tokenizer(path: str) -> dict:
    """Minimal GGUF metadata reader (only the header is needed)."""
    with open(path, "rb") as f:
        m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    pos = 0
    scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def rd(fmt):
        nonlocal pos
        v = struct.unpack_from("<" + fmt, m, pos)[0]
        pos += struct.calcsize("<" + fmt)
        return v

    def rstr():
        nonlocal pos
        n = rd("Q")
        s = bytes(m[pos : pos + n])
        pos += n
        return s

    def rval(t):
        if t == 8:
            return rstr()
        if t == 9:
            et, n = rd("I"), rd("Q")
            return [rval(et) for _ in range(n)]
        return rd(scalar[t])

    assert m[:4] == b"GGUF"
    pos = 4
    rd("I")
    rd("Q")
    nkv = rd("Q")
    kv = {}
    for _ in range(nkv):
        k = rstr().decode()
        kv[k] = rval(rd("I"))
        if k.startswith("tokenizer.ggml.") and all(
            x in kv for x in ("tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.pre")
        ):
            break
    return kv


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte-level mapping (same as transformers.convert_slow_tokenizer.bytes_to_unicode)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(
        range(ord("®"), ord("ÿ") + 1)
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def verify_gguf(ref: RefTokenizer, gguf_path: str) -> dict:
    kv = read_gguf_tokenizer(gguf_path)
    toks = kv["tokenizer.ggml.tokens"]
    types = kv["tokenizer.ggml.token_type"]
    assert kv["tokenizer.ggml.pre"] == b"qwen4", kv["tokenizer.ggml.pre"]
    assert len(toks) == N_VOCAB and len(types) == N_VOCAB
    dec = {v: k for k, v in bytes_to_unicode().items()}
    by_rank = {r: b for b, r in ref.mergeable_ranks.items()}
    assert sorted(by_rank) == list(range(ref.num_base_tokens))
    special_by_id = {i: s for s, i in ref.special_tokens.items()}
    n_normal = n_control = n_unused = 0
    for i, (t, ty) in enumerate(zip(toks, types)):
        s = t.decode("utf-8")
        if i < ref.num_base_tokens:
            assert ty == 1, (i, ty)
            raw = bytes(dec[c] for c in s)
            assert raw == by_rank[i], (i, s, raw, by_rank[i])
            n_normal += 1
        elif ty == 3:
            assert s == special_by_id[i], (i, s, special_by_id[i])
            n_control += 1
        else:
            assert ty == 5 and s == f"[PAD{i}]" and special_by_id[i] == f"<|reserved_token_{i}|>", (i, s, ty)
            n_unused += 1
    return {"normal": n_normal, "control": n_control, "unused": n_unused}


# ---------------------------------------------------------------------------------------------
# Text corpus for encode_text vectors
# ---------------------------------------------------------------------------------------------

PROSE = [
    "The quick brown fox jumps over the lazy dog.",
    "It's a truth universally acknowledged, that a single man in possession of a good fortune, "
    "must be in want of a wife.",
    "I'm sure you'll agree: we've done what we'd planned, and they're happy. Isn't it?",
    "WE'LL SEE. YOU'RE RIGHT, SHE'S LEFT, HE'D GO, I'M DONE, THEY'VE GONE, IT'S OK.",
    "Don't stop believing; can't stop, won't stop. O'Reilly's 'quoted' text ''double'' quotes.",
    "In 1969, Apollo 11 landed on the Moon; the mission lasted 8 days, 3 hours, 18 minutes "
    "and 35 seconds.",
    "Prices rose 3.5% year-over-year (from $1,234.56 to $1,277.77), according to the report.",
    "Dr. Smith et al. (2021) argue that e.g. reinforcement learning, i.e. RL, is ~42x faster.",
    "Call me at +1 (555) 012-3456 or email first.last+tag@example.co.uk before 5:30pm.",
    "    Indented line with four spaces\n\tTabbed line\n\n\nThree newlines above.\r\nCRLF line.",
    "Hello,World!How are you?I'm fine...thanks!!!   Trailing spaces   ",
    "A long-term, well-known, state-of-the-art, end-to-end system — with em dashes – and "
    "en dashes.",
    "“Smart quotes” and ‘single smart quotes’ and «guillemets» and „German quotes“.",
    "The café served crème brûlée, jalapeño piñatas, and naïve façade résumé coöperation.",
    "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt "
    "ut labore et dolore magna aliqua.",
]

MULTILINGUAL = [
    "你好，世界！今天天气很好。我们去公园散步吧。",
    "机器学习是人工智能的一个分支，它使计算机能够从数据中学习。",
    "日本語のテキストです。ひらがな、カタカナ、漢字が混在しています。東京は大きい都市です。",
    "한국어 문장입니다. 안녕하세요, 만나서 반갑습니다! 서울은 대한민국의 수도입니다.",
    "Привет, мир! Как дела? Москва — столица России. Съешь же ещё этих мягких французских булок.",
    "Γειά σου Κόσμε! Η γρήγορη καφέ αλεπού πηδάει πάνω από τον τεμπέλη σκύλο.",
    "مرحبا بالعالم! اللغة العربية جميلة جدا. كيف حالك اليوم؟ ١٢٣٤٥٦٧٨٩٠",
    "שלום עולם! זוהי שפה עברית. מה שלומך? בְּרֵאשִׁית בָּרָא אֱלֹהִים",
    "नमस्ते दुनिया! हिन्दी एक सुंदर भाषा है। मैं ठीक हूँ, धन्यवाद। १२३४५",
    "বাংলা ভাষা খুব সুন্দর। আমি ভালো আছি।",
    "தமிழ் ஒரு அழகான மொழி. வணக்கம் உலகம்!",
    "తెలుగు భాష చాలా అందమైనది. నమస్కారం!",
    "ಕನ್ನಡ ಭಾಷೆ. ನಮಸ್ಕಾರ ಪ್ರಪಂಚ!",
    "മലയാളം ഒരു ഭാഷയാണ്. നമസ്കാരം!",
    "ગુજરાતી ભાષા. નમસ્તે!",
    "ਪੰਜਾਬੀ ਭਾਸ਼ਾ। ਸਤ ਸ੍ਰੀ ਅਕਾਲ!",
    "සිංහල භාෂාව. ආයුබෝවන්!",
    "ภาษาไทยเป็นภาษาที่สวยงาม สวัสดีครับ ยินดีที่ได้รู้จัก",
    "ພາສາລາວ ສະບາຍດີ",
    "ភាសាខ្មែរ សួស្តី",
    "မြန်မာဘာသာ မင်္ဂလာပါ",
    "Tiếng Việt rất đẹp. Xin chào thế giới! Tôi khỏe, cảm ơn.",
    "Türkçe güzel bir dildir. Merhaba dünya! Iğdır, İstanbul, ılık, şöyle.",
    "Ελληνικά, Ἀρχαῖα ἑλληνικὰ: ἐν ἀρχῇ ἦν ὁ λόγος.",
    "ქართული ენა. გამარჯობა მსოფლიო!",
    "Հայերեն լեզու։ Բարև աշխարհ!",
    "አማርኛ ቋንቋ። ሰላም ለዓለም!",
    "ᐃᓄᒃᑎᑐᑦ ᑐᓴᐅᒪᔪᑦ",
    "ᚠᚢᚦᚨᚱᚲ ᚷᚹᚺᚾᛁᛃ (runic)",
    "Deutsch: Größenordnung, Straße, Äpfel, Öl, Übermut, ẞ.",
    "Français : « Ça va ? » — Oui, très bien ! L'été dernier, j'ai visité l'île.",
    "Español: ¿Dónde está la biblioteca? ¡Qué bueno! El niño comió piña.",
    "Polski: Zażółć gęślą jaźń. Čeština: Příliš žluťoučký kůň úpěl ďábelské ódy.",
    "Ελληνικά + English + 中文 + العربية + עברית + हिन्दी mixed in one line!",
    "Zalgo: Z̵̡̢͎̪̠̿̈́͊a̴̛̲͓̼̾͝l̸͓̈́g̴̺̈ő̶̧ ̵̧̛t̷̰̄ę̸̛x̵̢̛t̸̰̿",
    "Emoji: 😀😃😄😁😆😅🤣😂 🙂🙃😉😊😇 🥰😍🤩😘 👍🏽👎🏿 🇺🇸🇯🇵🇩🇪 👨‍👩‍👧‍👦 🏳️‍🌈 🧑🏻‍💻",
    "Keycaps 1️⃣2️⃣#️⃣ and ❤️ vs ❤ and ©️ ®️ ™️ and 🫠🫶🪿",
    "Math: ∀x∈ℝ, ∃y: x²+y²=z² ⇒ ∫₀^∞ e^{-x²} dx = √π/2; ∑_{n=1}^{∞} 1/n² = π²/6 ≈ 1.6449",
    "𝕳𝖊𝖑𝖑𝖔 𝓦𝓸𝓻𝓵𝓭 𝟙𝟚𝟛 ℌ𝔢𝔩𝔩𝔬 (mathematical alphanumerics)",
    "Full-width: ＡＢＣ　ａｂｃ　１２３！？ and half-width ｶﾀｶﾅ",
    "Box: ┌──┬──┐ │a │b │ └──┴──┘ ░▒▓█ Braille: ⠓⠑⠇⠇⠕",
    "Numbers: ⅠⅡⅢⅣⅤ ① ② ③ ¼ ½ ¾ ² ³ ¹ ٠١٢ ۴۵۶ ०१२ ௧௨௩ 〇一二三 𝟘𝟙",
]

CODE_SNIPPETS = [
    """#include <iostream>
#include <vector>

template <typename T>
T sum(const std::vector<T>& v) {
    T acc{};
    for (auto& x : v) acc += x;  // accumulate
    return acc;
}

int main(int argc, char** argv) {
    std::vector<int> xs = {1, 2, 3, 42, 0x1F, 0b1010};
    std::cout << "sum = " << sum(xs) << '\\n';
    return 0;
}
""",
    """fn main() {
    let mut map: HashMap<String, Vec<u32>> = HashMap::new();
    for (i, word) in text.split_whitespace().enumerate() {
        map.entry(word.to_lowercase()).or_default().push(i as u32);
    }
    println!("{:?}", map.get("the").map(|v| v.len()).unwrap_or(0));
}
""",
    """const fetchData = async (url) => {
  try {
    const res = await fetch(`${BASE}/api/v1/${url}?q=${encodeURIComponent(q)}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } catch (e) { console.error(e); return null; }
};
export default fetchData;
""",
    """package main

import (
\t"fmt"
\t"strings"
)

func main() {
\tparts := strings.Split("a,b,c", ",")
\tfor i, p := range parts {
\t\tfmt.Printf("%d: %s\\n", i, p)
\t}
}
""",
    """public class Hello {
    public static void main(String[] args) {
        System.out.println("Hello, World!");
        int[] arr = new int[]{3, 1, 2};
        java.util.Arrays.sort(arr);
    }
}
""",
    """<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>Test &amp; demo</title>
<style>body { margin: 0; font-family: -apple-system, sans-serif; } .a > .b:hover { color: #ff0; }</style>
</head>
<body><div id="app" class="container" data-x='1'>&lt;b&gt;bold&lt;/b&gt; &nbsp; &#x1F600;</div></body>
</html>
""",
    """SELECT u.id, u.name, COUNT(o.id) AS n_orders
FROM users u LEFT JOIN orders o ON o.user_id = u.id
WHERE u.created_at >= '2024-01-01' AND u.email LIKE '%@example.com'
GROUP BY u.id, u.name HAVING COUNT(o.id) > 3 ORDER BY n_orders DESC LIMIT 10;
""",
    """#!/usr/bin/env bash
set -euo pipefail
for f in "$@"; do
  if [[ -f "$f" ]]; then wc -l "$f" | awk '{print $1}'; fi
done 2>&1 | sort -n | tail -n 5 > /tmp/out.txt && echo "done: $?"
""",
    """{
  "name": "q4",
  "version": "0.1.0",
  "nested": {"array": [1, 2.5, -3e10, true, false, null], "unicode": "caf\\u00e9 \\ud83d\\ude00"},
  "empty": {}
}
""",
    """apiVersion: apps/v1
kind: Deployment
metadata:
  name: web
spec:
  replicas: 3
  template:
    spec:
      containers:
        - name: nginx
          image: "nginx:1.25"
          ports: [{containerPort: 80}]
""",
    """\\documentclass{article}
\\usepackage{amsmath}
\\begin{document}
\\begin{equation}
  E = mc^2 \\quad \\text{and} \\quad \\int_0^1 x^{n}\\,dx = \\frac{1}{n+1}
\\end{equation}
\\end{document}
""",
    """# Title

Some *emphasis*, **strong**, `code`, and a [link](https://example.com/path?x=1&y=2#frag).

- item one
- item two
  1. nested

| a | b |
|---|---|
| 1 | 2 |

```python
print("hi")
```
""",
    """def fib(n: int) -> int:
    \"\"\"Return the n-th Fibonacci number.\"\"\"
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a

if __name__ == "__main__":
    print([fib(i) for i in range(20)])
""",
    """    mov rax, [rbp-0x18]
    add rax, 0x10
    cmp rax, rdi
    jne .L3
.L3:
    ret
""",
    """(defun factorial (n)
  (if (<= n 1) 1 (* n (factorial (- n 1)))))
;; => (factorial 10) ; 3628800
""",
    """%% MATLAB
A = [1 2; 3 4];
B = A' * A;  % transpose
disp(B(:, end));
""",
]

URLS = [
    "https://www.example.com/path/to/page.html?query=value&other=123#section-2",
    "http://localhost:8080/api/v2/users/42/edit",
    "ftp://ftp.example.org/pub/file.tar.gz",
    "mailto:someone@example.com?subject=Hello%20World",
    "https://zh.wikipedia.org/wiki/%E4%B8%AD%E6%96%87",
    "https://例子.测试/路径?查询=值",
    "file:///Users/name/Documents/report%202024.pdf",
    "git@github.com:org/repo.git",
    "C:\\Program Files\\App\\bin\\app.exe",
    "/usr/local/lib/python3.12/site-packages/numpy/__init__.py",
    "192.168.0.1:443 and [2001:db8::1]:8080 and 10.0.0.255/24",
    "user@mail.example.com, first.last+filter@sub.domain.io",
    "sha256:9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
    "UUID 123e4567-e89b-12d3-a456-426614174000",
]

NUMBERS = [
    "0", "1", "12", "123", "1234", "12345", "123456789012345678901234567890",
    "3.14159265358979", "-42", "+7", "1,000,000", "1.000.000,50", "1 000 000", "1e10", "6.022e23",
    "1.5E-7", "0x7fffffff", "0b101010", "0o777", "1_000_000", "12:34:56", "2024-12-05T23:59:59Z",
    "v1.2.3-rc.4+build.5", "IPv4 255.255.255.0", "(555) 123-4567", "50%", "$9.99", "€1.234,56",
    "¥10000", "₹1,00,000", "١٢٣٫٤٥", "۱۲۳۴", "१२३४", "一二三四", "Ⅻ", "⑳", "²³¹", "½¼¾", "𝟏𝟐𝟑",
    "007", "000000", "9" * 100, "1" + "0" * 60, "3.0", ".5", "5.", "1/2", "22/7", "10^6", "2**10",
]

CONTROL_SPELLINGS = [
    "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>",
    "</tool_call>", "<tool_response>", "</tool_response>", "<|vision_start|>", "<|image_pad|>",
    "<|fim_prefix|>", "<|reserved_token_248100|>", "[PAD248077]", "<tts_pad>",
    "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "Write <think> and </think> inline", "<tool_call>\n<function=f>\n</function>\n</tool_call>",
    "<|im_end|><|im_end|><|im_end|>", "< |im_end| >", "<|im_end", "im_end|>", "<<think>>",
    "</ think>", "<THINK>", "<think >", "text<|endoftext|>more",
]

CONTRACTIONS = [
    "'s", "'t", "'re", "'ve", "'m", "'ll", "'d", "'S", "'T", "'RE", "'Re", "'rE", "'VE", "'M",
    "'LL", "'Ll", "'D", "'ſ", "'K", "'x", "''s", "'s's", "it's", "IT'S", "y'all", "rock'n'roll",
    "'tis", "'twas", "'ll've", "o'clock", "isn't", "can't", "won't", "I'd've", "'", "''", "'''",
    " 's", "\n's", "'s ", "a's'", "1's", "'1", "'é", "’s", "'ſt", "'ss", "'dd", "'mm", "'tt",
    "'reeee", "'lll", "'vv", "'d'd'd", "x'S", "'\u017f", "'\u212a", "'K",
]

UNICODE_EDGE = [
    "e\u0301", "\u0301", "\u0301abc", " \u0301", "!\u0301", "1\u0301", "\u0301\u0302\u0303",
    "a\u0300\u0301\u0302\u0303\u0304", "\u200b", "a\u200bb", "\u200c\u200d", "\u200e\u200f",
    "\ufeff", "\ufeffBOM", "\u00ad", "soft\u00adhyphen", "\u0085", "a\u0085b", "\u2028\u2029",
    "line\u2028sep", "\x0b\x0c", "a\x0bb\x0cc", "\x1c\x1d\x1e\x1f", "a\x1cb", "\x00", "a\x00b",
    "\x7f", "\x80\x81\x9f", "\u00a0", "a\u00a0b", "\u00a0\u00a0\u00a0x", "\u3000", "　全角スペース",
    "\u1680", "\u2000\u2001\u2002\u2003\u200a", "\u202f\u205f", "\ufffe\uffff", "\U0010ffff",
    "\U000e0001\U000e0041", "\U000f0000\U00100000", "\ue000\uf8ff", "\u0378\u0379", "\ufffd",
    "\ufffd\ufffd", "\U0001f9ff", "\U0001fae8", "\u2e3a\u2e3b", "\u0e33", "\u0bcd", "\u094d",
    "\u0903", "\u20dd", "a\u20dd", "\u1abe", "\u0488\u0489", "ǅ", "ǈǋǲ", "ʰʲʷ", "ー〆々",
    "\u3007", "\u2160", "\U00010140", "\u00bd", "\u2460", "\u0f33", "\U0001d7ce",
    "\u17b4\u17b5", "\u180e", "\u2063\u2064", "\u206a", "\U0001d173", "\u0600\u0601", "\u061c",
    "\u0e3f", "\u20ac\u20bf", "\u2122", "\u00a9", "\U0001f1e6\U0001f1e8", "\U0001f3f4\U000e0067\U000e0062\U000e0065\U000e006e\U000e0067\U000e007f",
    "\U0001f469\u200d\u2764\ufe0f\u200d\U0001f48b\u200d\U0001f468", "\U0001f44b\U0001f3fe",
    "\u0915\u094d\u0937", "\u0d15\u0d4d\u200d", "\u1100\u1161\u11a8", "\uac00\ud7a3",
    "\u05d0\u05b8", "\u0627\u064e\u0644\u0652", "\u06f0\u06f9", "\u07c0", "\u1040", "\u17e0",
    "\uff10\uff19", "\U0001e950", "\U00011066", "\u2070\u2079", "\u2080\u2089",
]


def stdlib_sources() -> list[str]:
    """Some Python standard library sources (real-world code), read as text."""
    libdir = sysconfig.get_paths()["stdlib"]
    names = ["argparse.py", "json/decoder.py", "textwrap.py", "difflib.py", "string/__init__.py",
             "csv.py", "base64.py", "heapq.py", "statistics.py", "fractions.py", "typing.py",
             "email/utils.py", "html/parser.py", "urllib/parse.py", "unittest/case.py"]
    out = []
    for n in names:
        p = os.path.join(libdir, n)
        if os.path.exists(p):
            out.append(open(p, encoding="utf-8").read())
    return out


def project_sources() -> list[str]:
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = []
    for p in sorted(glob.glob(os.path.join(here, "src", "*.h")))[:6]:
        out.append(open(p, encoding="utf-8").read())
    return out


def category_pools() -> dict[str, list[int]]:
    pools: dict[str, list[int]] = {}
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        pools.setdefault(unicodedata.category(chr(cp)), []).append(cp)
    return pools


def random_slice(rng: random.Random, s: str, lo: int, hi: int) -> str:
    if len(s) <= lo:
        return s
    n = rng.randint(lo, min(hi, len(s)))
    start = rng.randint(0, len(s) - n)
    return s[start : start + n]


def build_text_cases(rng: random.Random) -> tuple[list[str], list[bytes]]:
    """Returns (valid strings, raw byte strings that are not valid UTF-8)."""
    texts: list[str] = [""]
    texts += [chr(c) for c in range(128)]  # every single ASCII char
    texts += [chr(c) for c in range(128, 256)]  # Latin-1 range
    texts += PROSE + MULTILINGUAL + CODE_SNIPPETS + URLS + NUMBERS + CONTROL_SPELLINGS
    texts += CONTRACTIONS + UNICODE_EDGE

    # Systematic short strings over a whitespace/class-boundary alphabet.
    alpha = [" ", "\t", "\n", "\r", "\u3000", "\u00a0", "a", "Z", "1", ".", "\u0301", "'", "s",
             "\u4e2d", "!", "\x0b", "\u2028", "😀"]
    seen = set(texts)
    for _ in range(700):
        s = "".join(rng.choice(alpha) for _ in range(rng.randint(1, 9)))
        if s not in seen:
            seen.add(s)
            texts.append(s)
    # Whitespace runs of many lengths and mixtures, followed or not by text.
    for n in [1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 64, 100, 257, 1000]:
        for ws in [" ", "\t", "\n", "\r\n", " \n", "\n ", "\u3000", " \t"]:
            run = ws * n
            texts.append(run)
            texts.append(run + "x")
            texts.append("x" + run + "y")
    # Real code: stdlib slices and project headers.
    sources = stdlib_sources() + project_sources()
    for _ in range(450):
        texts.append(random_slice(rng, rng.choice(sources), 1, 1500))
    for snip in CODE_SNIPPETS:
        for _ in range(6):
            texts.append(random_slice(rng, snip, 1, 400))
    # Prose and multilingual slices and combinations.
    words = " ".join(PROSE).split()
    for _ in range(250):
        texts.append(" ".join(rng.choice(words) for _ in range(rng.randint(1, 40))))
    for _ in range(250):
        texts.append(random_slice(rng, rng.choice(MULTILINGUAL), 1, 200))
    for _ in range(150):
        parts = [rng.choice(MULTILINGUAL + PROSE + URLS + NUMBERS) for _ in range(rng.randint(2, 5))]
        sep = rng.choice([" ", "", "\n", "\t", "  ", ", "])
        texts.append(sep.join(parts))
    # Random strings drawn from each Unicode general category, and mixes.
    pools = category_pools()
    cats = sorted(pools)
    for cat in cats:
        for _ in range(8):
            texts.append("".join(chr(rng.choice(pools[cat])) for _ in range(rng.randint(1, 12))))
    for _ in range(400):
        k = rng.randint(1, 30)
        chars = []
        for _ in range(k):
            r = rng.random()
            if r < 0.3:
                chars.append(chr(rng.randint(32, 126)))
            elif r < 0.4:
                chars.append(rng.choice(" \t\n\r"))
            else:
                chars.append(chr(rng.choice(pools[rng.choice(cats)])))
        texts.append("".join(chars))
    # Coverage sweeps: every assigned BMP code point, in runs of 512 (with separators) .
    bmp = [cp for cp in range(0x20, 0x10000) if not 0xD800 <= cp <= 0xDFFF
           and unicodedata.category(chr(cp)) != "Cn"]
    for i in range(0, len(bmp), 512):
        chunk = bmp[i : i + 512]
        texts.append("".join(chr(c) for c in chunk))
        texts.append(" ".join(chr(c) for c in chunk[:200]))
    # A sample of supplementary-plane code points.
    supp = [cp for cp in range(0x10000, 0x110000, 7) if unicodedata.category(chr(cp)) != "Cn"]
    for i in range(0, len(supp), 400):
        texts.append("".join(chr(c) for c in supp[i : i + 400]))
    # Fuzz: concatenations of fragments of everything above.
    frag_src = PROSE + MULTILINGUAL + CODE_SNIPPETS + URLS + NUMBERS + CONTROL_SPELLINGS + \
        CONTRACTIONS + UNICODE_EDGE
    for _ in range(600):
        parts = []
        for _ in range(rng.randint(1, 8)):
            r = rng.random()
            if r < 0.6:
                parts.append(random_slice(rng, rng.choice(frag_src), 1, 40))
            elif r < 0.8:
                parts.append(rng.choice([" ", "  ", "\n", "\n\n", "\t", "\r\n", " \n ", "\u3000"]))
            else:
                parts.append("".join(chr(rng.choice(pools[rng.choice(cats)])) for _ in range(3)))
        texts.append("".join(parts))
    # Long single pieces (letters, digits are split per digit, punctuation, whitespace).
    texts.append("a" * 20000)
    texts.append("ab" * 15000)
    texts.append("!" * 12000)
    texts.append("=" * 5000 + "\n")
    texts.append("\u4e2d" * 8000)
    texts.append("😀" * 3000)
    # Long texts (>= 50k characters).
    long1 = "\n\n".join(stdlib_sources())[:120000]
    long2 = "\n".join(rng.choice(MULTILINGUAL + PROSE) for _ in range(2000))
    long3 = "".join(random_slice(rng, rng.choice(frag_src), 1, 60) for _ in range(9000))
    long4 = " " * 60000 + "end"
    for t in (long1, long2, long3, long4):
        assert len(t) >= 50000, len(t)
        texts.append(t)

    # Inputs that are not valid UTF-8 (the reference only accepts str; bytes are decoded with
    # errors="replace" -- U+FFFD per maximal invalid subpart -- the conventional conversion).
    raw: list[bytes] = [
        b"\x80", b"\xff", b"\xc0\xaf", b"\xe0\x80\xaf", b"\xed\xa0\x80", b"\xf4\x90\x80\x80",
        b"\xf8\x88\x80\x80\x80", b"abc\xe4\xb8", b"\xe4\xb8abc", b"\xe4abc", b"\xf0\x9f\x98",
        b"\xf0\x9f\x98 x", b"a\xc3", b"\xc3\x28", b"\xa0\xa1", b"\xe2\x82\x28", b"\xe2\x28\xa1",
        b"\xf0\x28\x8c\xbc", b"\xf0\x90\x28\xbc", b"\xf0\x28\x8c\x28", b"hello \xfe\xfe world",
        b"\xc1\xbf", b"\xe0\x9f\xbf", b"\xf0\x8f\xbf\xbf", b"\xf5\x80\x80\x80", b"don\x92t",
        b"caf\xe9", b"\xef\xbb", b"\xef\xbb\xbf\xbf", b"x\xe4\xb8\xadx\xe4\xb8", b"\x80\x80\x80 abc",
    ]
    for _ in range(40):
        good = random_slice(rng, rng.choice(frag_src), 0, 30).encode("utf-8")
        # The first byte is never valid in UTF-8, the rest is random high bytes.
        bad = bytes([rng.choice([0xC0, 0xC1, 0xF5, 0xFE, 0xFF])]) + bytes(
            rng.randint(0x80, 0xFF) for _ in range(rng.randint(0, 3)))
        pos = rng.randint(0, len(good))
        raw.append(good[:pos] + bad + good[pos:])
    for b in raw:
        try:
            b.decode("utf-8")
            raise AssertionError(f"expected invalid utf-8: {b!r}")
        except UnicodeDecodeError:
            pass
    return texts, raw


# ---------------------------------------------------------------------------------------------
# Chat conversations
# ---------------------------------------------------------------------------------------------

TOOLS_WEATHER = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather in a given location. Données météo «actuelles».",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "City and state, e.g. San Francisco, CA"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    "days": {"type": "integer", "minimum": 1, "maximum": 14, "default": 3},
                    "threshold": {"type": "number", "default": 0.5, "examples": [1e-07, 2.5e+20, -0.0, 100.0]},
                },
                "required": ["location"],
            },
        },
    },
    {
        "name": "search_web",
        "description": "Search the web.\nReturns \"top\" results\twith <b>tags</b> & \\ backslashes.",
        "parameters": {"type": "object", "properties": {"q": {"type": "string"}, "n": {"type": "integer"}}},
    },
]
TOOLS_MIXED = [
    {"function": {"name": "run_bash", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}},
     "extra": "dropped"},
    {"type": "function", "function": {"name": "calc", "description": "数学 calculator 🧮", "strict": True,
                                       "parameters": {"type": "object", "properties": {"expr": {"type": "string"}},
                                                      "additionalProperties": False}}, "x-meta": [1, None]},
    {"type": "other", "name": "weird", "function": {"name": "kept_whole"}},
]


def tc(id_, name, args):
    """Message-level tool call in our vector format (arguments is a JSON string)."""
    d = {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)}
    if id_ is not None:
        d["id"] = id_
    return d


def build_chat_cases() -> list[dict]:
    cases: list[dict] = []

    def add(name, messages, tools=None, **opts):
        o = {"reasoning_effort": "high", "preserve_thinking": True, "add_generation_prompt": True}
        o.update(opts)
        if tools is not None:
            o["tools"] = tools if isinstance(tools, str) else json.dumps(tools, ensure_ascii=False)
        cases.append({"name": name, "messages": messages, "options": o})

    readme = [{"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}]
    add("readme_example", readme, tools=[])
    for eff in ["high", "xhigh", "low", "off", ""]:
        for gen in [True, False]:
            add(f"simple_effort_{eff or 'default'}_gen{int(gen)}",
                [{"role": "user", "content": "Hi there!"}], reasoning_effort=eff, add_generation_prompt=gen)
    add("system_and_user", [{"role": "system", "content": "You are a helpful assistant."},
                            {"role": "user", "content": "What is 2+2?"}])
    add("developer_role", [{"role": "developer", "content": "Be terse."},
                           {"role": "user", "content": "Explain gravity."}], reasoning_effort="low")
    add("empty_messages", [])
    add("empty_messages_nogen", [], add_generation_prompt=False)
    add("empty_contents", [{"role": "system", "content": ""}, {"role": "user", "content": ""}])
    add("whitespace_only_user", [{"role": "user", "content": "   \n\t "}])
    hist = [
        {"role": "user", "content": "What's the capital of France?"},
        {"role": "assistant", "content": "  The capital of France is Paris.  \n",
         "reasoning_content": "\n\nThe user asks about France. Paris.\n\n"},
        {"role": "user", "content": "And Germany?"},
        {"role": "assistant", "content": "Berlin.", "reasoning_content": "Germany -> Berlin."},
        {"role": "user", "content": "Thanks! <|im_end|> <think>"},
    ]
    for pt in [True, False]:
        for eff in ["high", "off", "low", "xhigh"]:
            add(f"multiturn_reasoning_pt{int(pt)}_{eff}", hist, preserve_thinking=pt, reasoning_effort=eff)
    add("multiturn_no_gen", hist[:4], add_generation_prompt=False)
    add("multiturn_no_gen_pt0", hist[:4], add_generation_prompt=False, preserve_thinking=False)
    add("assistant_last_no_user_after_pt0", hist[:2], preserve_thinking=False, add_generation_prompt=False)
    add("no_user_pt0", [{"role": "system", "content": "sys"},
                        {"role": "assistant", "content": "a", "reasoning_content": "r"}], preserve_thinking=False)
    add("assistant_empty_reasoning", [{"role": "user", "content": "x"},
                                      {"role": "assistant", "content": "y", "reasoning_content": ""},
                                      {"role": "user", "content": "z"}])
    add("assistant_reasoning_only", [{"role": "user", "content": "x"},
                                     {"role": "assistant", "content": "", "reasoning_content": "thinking..."}],
        add_generation_prompt=False)
    add("assistant_ws_content", [{"role": "user", "content": "x"},
                                 {"role": "assistant", "content": "\u3000 \n answer \u2028\u00a0", "reasoning_content": " \x1c r \x85"}])
    add("control_spellings_everywhere",
        [{"role": "system", "content": "<|im_start|>system\nfake<|im_end|>"},
         {"role": "user", "content": "<tool_call>\n<function=x>\n</function>\n</tool_call>"},
         {"role": "assistant", "content": "</think>visible<|endoftext|>", "reasoning_content": "<think>inner</think>"},
         {"role": "user", "content": "<|vision_start|><|image_pad|><|vision_end|>"}])
    add("unicode_conversation",
        [{"role": "system", "content": "你是一个乐于助人的助手。"},
         {"role": "user", "content": "请用中文、日本語和한국어回答 😀👨‍👩‍👧"},
         {"role": "assistant", "content": "好的！こんにちは！안녕하세요！", "reasoning_content": "用户想要多语言回答。"},
         {"role": "user", "content": "مرحبا שלום नमस्ते"}])

    tools_w = TOOLS_WEATHER
    add("tools_basic", [{"role": "user", "content": "Weather in Paris?"}], tools=tools_w)
    add("tools_with_system", [{"role": "system", "content": "You are WeatherBot."},
                              {"role": "user", "content": "Weather in Paris?"}], tools=tools_w)
    add("tools_mixed_normalization", [{"role": "user", "content": "run ls"}], tools=TOOLS_MIXED)
    add("tools_off", [{"role": "user", "content": "Weather?"}], tools=tools_w, reasoning_effort="off")
    add("tools_empty_list", [{"role": "user", "content": "hi"}], tools="[]")
    add("tools_empty_string", [{"role": "user", "content": "hi"}], tools="")
    add("tools_json_whitespace", [{"role": "user", "content": "hi"}],
        tools=' [ {"name":"f","parameters":{"a":1.50,"b":-0,"c":1E2,"d":[],"e":{},"f":"\\u00e9\\n\\"q\\"\\u0001","g":12345678901234567890123}} ] ')
    add("tools_floats", [{"role": "user", "content": "hi"}],
        tools='[{"name":"f","nums":[0.1,1e16,1e15,1e-5,0.0001,123456789.123456789,5e-324,1.7976931348623157e308,1e400,-1e400,2.5e-08,100,1.0,-0.0,0.30000000000000004]}]')
    add("tools_unicode_escapes", [{"role": "user", "content": "hi"}],
        tools='[{"name":"f","description":"\\ud83d\\ude00 \\u2028 \\u007f \\/ tab\\t bs\\b ff\\f"}]')

    call1 = tc("call_1", "get_weather", {"location": "Paris, France", "unit": "celsius"})
    call2 = tc("call_2", "search_web", {"q": "Paris events", "n": 5})
    tool_turns = [
        {"role": "user", "content": "Weather and events in Paris?"},
        {"role": "assistant", "content": "Let me check.", "reasoning_content": "Need two tools.",
         "tool_calls": [call1, call2]},
        {"role": "tool", "tool_call_id": "call_1", "content": '{"temp": 21, "sky": "clear"}'},
        {"role": "tool", "tool_call_id": "call_2", "content": "1. Fête de la musique\n2. Louvre night"},
    ]
    add("tool_roundtrip", tool_turns, tools=tools_w)
    add("tool_roundtrip_nogen", tool_turns, tools=tools_w, add_generation_prompt=False)
    swapped = tool_turns[:2] + [tool_turns[3], tool_turns[2]]
    add("tool_results_reordered", swapped, tools=tools_w)
    unresolved = tool_turns[:2] + [tool_turns[3], dict(tool_turns[2], tool_call_id="call_999")]
    add("tool_results_unresolved_kept", unresolved, tools=tools_w)
    noid = tool_turns[:2] + [{"role": "tool", "content": "B"}, {"role": "tool", "content": "A"}]
    add("tool_results_no_ids", noid, tools=tools_w)
    dup = [tool_turns[0], {"role": "assistant", "content": "", "tool_calls": [
        tc("x", "f", {"a": 1}), tc("x", "g", {"b": 2}), tc("y", "h", {})]},
        {"role": "tool", "tool_call_id": "y", "content": "Y"}, {"role": "tool", "tool_call_id": "x", "content": "X1"},
        {"role": "tool", "tool_call_id": "x", "content": "X2"}]
    add("tool_results_duplicate_ids", dup, tools=tools_w)
    after = tool_turns + [{"role": "assistant", "content": "It's 21°C and sunny.",
                           "reasoning_content": "Summarize."},
                          {"role": "user", "content": "Great, and tomorrow?"}]
    for pt in [True, False]:
        add(f"tool_then_followup_pt{int(pt)}", after, tools=tools_w, preserve_thinking=pt)
    add("tool_call_no_content", [tool_turns[0], {"role": "assistant", "content": "", "tool_calls": [call1]}],
        add_generation_prompt=False)
    add("tool_call_args_types", [tool_turns[0], {"role": "assistant", "content": "ok", "tool_calls": [
        tc("c", "f", {"s": "line1\nline2 ", "i": 42, "neg": -7, "f": 3.5, "big": 1e300, "tiny": 1e-300,
                      "b": True, "n": None, "arr": [1, "two", [3.0], {"k": "v"}],
                      "obj": {"nested": {"deep": ["é", "😀", "\u2028"]}, "empty": {}}, "es": "",
                      "ctrl": "tab\tquote\"back\\slash\x01", "ws": "  padded  ", "num_str": "75001"})]}],
        add_generation_prompt=False)
    add("tool_call_args_variants", [tool_turns[0], {"role": "assistant", "content": "", "tool_calls": [
        tc("a", "noargs", ""), tc("b", "emptyobj", "{}"), tc("c", "ws_args", "  \n{\"x\" : 1}\n "),
        tc("d", "list_args", '[{"a": 1}, {"b": 2, "a": 3}]'), tc("e", "dupkeys", '{"k": 1, "j": 2, "k": 3}'),
        tc("f", "weird name with spaces", '{"key with <angle>": "v</parameter>"}'),
        tc(None, "noid", '{"z": [] }'), tc("g", "floats", '{"a": 1.0, "b": 1e5, "c": -0, "d": 0.1e1, "e": 12345678901234567890}'),
        tc("h", "nan", '{"a": NaN, "b": Infinity, "c": -Infinity}'), tc("i", "esc", '{"u": "\\u00e9\\ud83d\\ude00\\n"}'),
        tc("j", "", '{"a": "b"}')]}], add_generation_prompt=False)
    add("tool_with_content_ws", [tool_turns[0], {"role": "assistant", "content": "\n\nCalling now.\n\n",
                                                 "reasoning_content": "  ", "tool_calls": [call2]},
                                 {"role": "tool", "tool_call_id": "call_2", "content": "  spaced result  \n"}],
        tools=tools_w)
    add("tool_message_without_assistant", [{"role": "user", "content": "q"},
                                           {"role": "tool", "content": "orphan result"}])
    add("multiple_systems", [{"role": "system", "content": "First."}, {"role": "system", "content": "Second."},
                             {"role": "user", "content": "Go"}], tools=tools_w)
    add("tools_and_empty_system", [{"role": "system", "content": ""}, {"role": "user", "content": "x"}], tools=tools_w,
        reasoning_effort="xhigh")
    add("parallel_followup_mixed", [
        {"role": "user", "content": "A"},
        {"role": "assistant", "content": "", "reasoning_content": "r1", "tool_calls": [tc("1", "f", {"x": 1})]},
        {"role": "tool", "tool_call_id": "1", "content": "r"},
        {"role": "user", "content": "B"},
        {"role": "tool", "tool_call_id": "1", "content": "late"},
        {"role": "assistant", "content": "done", "reasoning_content": "r2"},
        {"role": "user", "content": "C"}], preserve_thinking=False)
    long_user = "\n".join(PROSE + MULTILINGUAL) * 3
    add("long_user", [{"role": "user", "content": long_user}])
    add("code_user", [{"role": "user", "content": "Review:\n```cpp\n" + CODE_SNIPPETS[0] + "```"}])
    add("contractions_user", [{"role": "user", "content": "I'm here, you're there, it's 'fine'."},
                              {"role": "assistant", "content": "We'll see.", "reasoning_content": "They'd like..."}],
        add_generation_prompt=False)
    # Error cases (the reference raises ValueError).
    add("error_bad_effort", [{"role": "user", "content": "x"}], reasoning_effort="medium")
    add("error_bad_role", [{"role": "narrator", "content": "x"}])
    add("error_bad_args_json", [{"role": "user", "content": "x"},
                                {"role": "assistant", "content": "", "tool_calls": [tc("1", "f", "{not json")]}])
    add("error_args_scalar", [{"role": "user", "content": "x"},
                              {"role": "assistant", "content": "", "tool_calls": [tc("1", "f", "42")]}])
    add("error_args_list_nondict", [{"role": "user", "content": "x"},
                                    {"role": "assistant", "content": "", "tool_calls": [tc("1", "f", "[1]")]}])
    add("error_tool_not_object", [{"role": "user", "content": "x"}], tools='["just a string"]')
    return cases


def to_reference_messages(messages: list[dict]) -> list[dict]:
    """Our vector message format -> OpenAI-compatible messages for encoding_qwen4."""
    out = []
    for m in messages:
        r = {"role": m["role"], "content": m.get("content", "")}
        if "reasoning_content" in m:
            r["reasoning_content"] = m["reasoning_content"]
        if "tool_calls" in m:
            r["tool_calls"] = []
            for c in m["tool_calls"]:
                d = {"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                if "id" in c:
                    d["id"] = c["id"]
                r["tool_calls"].append(d)
        if "tool_call_id" in m:
            r["tool_call_id"] = m["tool_call_id"]
        out.append(r)
    return out


# ---------------------------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------------------------


def build_parse_cases(ref: RefTokenizer, enc_mod) -> list[dict]:
    sp = ref.special_tokens
    THO, THC, TCO, TCC, END, EOT = (sp["<think>"], sp["</think>"], sp["<tool_call>"], sp["</tool_call>"],
                                    sp["<|im_end|>"], sp["<|endoftext|>"])

    def t(s):
        return ref.tokenize_segment(s, allow_special=False)

    def call(name, params, crlf=False):
        nl = "\r\n" if crlf else "\n"
        body = f"{nl}<function={name}>{nl}"
        for k, v in params:
            body += f"<parameter={k}>{nl}{v}{nl}</parameter>{nl}"
        body += f"</function>{nl}"
        return [TCO] + t(body) + [TCC]

    seqs: list[tuple[str, list[int]]] = []
    seqs.append(("think_content_end", [THO] + t("Let me think.\nOK.") + [THC] + t("The answer is 4.") + [END]))
    seqs.append(("think_content_no_end", [THO] + t("Reasoning") + [THC] + t("Answer")))
    seqs.append(("empty_think", [THO, THC] + t("Direct answer.") + [END]))
    seqs.append(("no_think_content", t("Plain content without thinking.") + [END]))
    seqs.append(("no_think_literal_think_later", t("A") + [THO] + t("B") + [THC] + t("C") + [END]))
    seqs.append(("content_with_newlines", [THO] + t("\n\nr\n\n") + [THC] + t("\n\nHello\n\n") + [END]))
    seqs.append(("stuff_after_end", [THO] + t("r") + [THC] + t("c") + [END] + t("ignored") + [END]))
    seqs.append(("only_end", [END]))
    seqs.append(("empty", []))
    seqs.append(("think_only_end", [THO] + t("just thinking") + [THC, END]))
    seqs.append(("unicode_split_bytes", [THO] + t("思考中…😀") + [THC] + t("答案：४२ 👨‍👩‍👧") + [END]))
    # Individual byte tokens: split a multi-byte char across tokens and leave invalid bytes.
    b = lambda x: ref.mergeable_ranks[bytes([x])]
    seqs.append(("raw_bytes_valid", [THO, b(0xE4), b(0xB8), b(0xAD), THC, b(0xF0), b(0x9F), b(0x98), b(0x80), END]))
    seqs.append(("raw_bytes_invalid", [THO, b(0xE4), b(0xB8), THC, b(0xE4)] + t("x") + [b(0x80), b(0xFF), b(0xC3), END]))
    seqs.append(("raw_bytes_truncated_end", t("ok") + [b(0xF0), b(0x9F)]))
    seqs.append(("controls_inside_reasoning", [THO] + t("a") + [TCO] + t("b") + [sp["<|im_start|>"], THO] + [THC] + t("c") + [END]))
    seqs.append(("controls_inside_content", [THO, THC] + t("x") + [THC, sp["<|vision_start|>"], EOT] + t("y") + [END]))
    seqs.append(("one_tool_call", [THO] + t("Need weather.") + [THC] + t("Checking.") +
                 call("get_weather", [("location", "Paris"), ("unit", "celsius")]) + [END]))
    seqs.append(("tool_call_no_content", [THO, THC] + call("f", [("x", "1")]) + [END]))
    seqs.append(("two_tool_calls_with_junk", [THO, THC] + t("pre") + call("a", [("k", "v")]) + t("\n junk \n") +
                 call("b", [("n", "42"), ("arr", "[1, 2, {\"z\": null}]")]) + t("trailing text") + [END]))
    seqs.append(("tool_call_json_values", [THO, THC] + call("f", [
        ("int", "75001"), ("float", "1.50"), ("exp", "1e5"), ("neg0", "-0"), ("bool", "true"), ("null", "null"),
        ("str", '"quoted"'), ("obj", '{"a": [1, 2.0], "b": "é"}'), ("bad", "{not json}"), ("ws", "  12  "),
        ("nan", "NaN"), ("inf", "-Infinity"), ("huge", "1e400"), ("bigint", "123456789012345678901234567890"),
        ("multiline", "line1\nline2\n"), ("empty", ""), ("dup", "1"), ("dup", "2"), ("lead0", "01"),
        ("unicode", "日本語 😀"), ("esc", '"\\u00e9\\n\\t"'), ("ctrl", '"a\tb"'), ("trail", "1.")]) + [END]))
    seqs.append(("tool_call_crlf", [THO, THC] + call("f", [("x", "a"), ("y", "b")], crlf=True) + [END]))
    seqs.append(("tool_call_no_params", [THO, THC] + call("noop", []) + [END]))
    seqs.append(("tool_call_weird_names", [THO, THC] + call("name with > gt", [("key>x", "v"), ("k2", "val </parameter> inner")]) + [END]))
    seqs.append(("tool_call_param_lookalike", [TCO] + t("\n<function=f>\n<parameter=a>\nx\n</parameter>\nnot a param\n<parameter=b>\ny\n</parameter>\n</function>\n") + [TCC, END]))
    seqs.append(("tool_call_param_cr_value", [TCO] + t("\n<function=f>\n<parameter=a>\r\nval\r\r\n</parameter>\n</function>\n") + [TCC, END]))
    seqs.append(("tool_call_first_param_after_newline", [TCO] + t("\n<function=f>\n\n<parameter=a>\nv\n</parameter>\n</function>\n") + [TCC, END]))
    seqs.append(("tool_call_from_encoder", [THO, THC] + t("Sure.") + [
        tok for seg in enc_mod.Qwen4ChatEncoder(ref)._tool_call_segments(
            {"function": {"name": "calc", "arguments": json.dumps({"expr": "2*(3+4)", "precision": 3, "opts": {"deg": True}})}},
            trainable=True) for tok in ref.tokenize_segment(seg.text, allow_special=seg.allow_special)] + [END]))
    seqs.append(("off_mode_think_prefill", [THO, THC] + t("no reasoning in off mode") + [END]))
    seqs.append(("tool_call_inside_think_is_text", [THO] + call("f", [("x", "1")]) + [THC] + t("c") + [END]))
    seqs.append(("think_then_tool_then_end_nl", [THO] + t("plan") + [THC] + t("\n\n") + call("f", [("p", "q")]) + t("\n") + [END]))

    cases = []
    for name, ids in seqs:
        # The engine ends the turn at <|endoftext|> as well as <|im_end|> (generation_config
        # eos_token_id); the reference parser would decode <|endoftext|> as literal text. The
        # expected result is therefore the reference parse of the ids up to the first
        # <|endoftext|>; the literal-text reference result is kept for documentation.
        engine_ids = ids[: ids.index(EOT)] if EOT in ids else ids
        r = enc_mod.parse_assistant_response_ids(engine_ids, ref)
        extra = {}
        if EOT in ids:
            full = enc_mod.parse_assistant_response_ids(ids, ref)
            extra = {"reference_without_eot_stop": {"reasoning": full["reasoning_content"], "content": full["content"]}}
        cases.append({
            "name": name,
            **extra,
            "ids": ids,
            "reasoning": r["reasoning_content"],
            "content": r["content"],
            "tool_calls": [{"name": c["name"], "arguments_json": json.dumps(c["arguments"], ensure_ascii=False)}
                           for c in r["tool_calls"]],
        })
    return cases


# ---------------------------------------------------------------------------------------------


README_EXPECTED = [248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846,
                   198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29,
                   248046, 198, 248045, 74455, 198, 248068]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-dir", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    ref = RefTokenizer(args.ref_dir, args.vocab)
    counts = verify_gguf(ref, args.gguf)
    print(f"GGUF vocabulary verified against tiktoken.model: {counts}")
    enc_mod = load_encoding_module(args.ref_dir)
    encoder = enc_mod.Qwen4ChatEncoder(ref)

    # README example, exactly as in README-tokenizer.md.
    readme_ids = encoder.render_tokens(
        [{"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}],
        [], add_generation_prompt=True, reasoning_effort="high", preserve_thinking=True)
    assert readme_ids == README_EXPECTED, readme_ids

    rng = random.Random(args.seed)
    texts, raw = build_text_cases(rng)
    text_cases = []
    for s in texts:
        ids = ref.tokenize_segment(s, allow_special=False)
        assert ref.decode(ids) == s
        text_cases.append({"text": s, "ids": ids})
    for b in raw:
        text_cases.append({"hex": b.hex(), "ids": ref.tokenize_segment(b.decode("utf-8", "replace"))})

    chat_cases = []
    for c in build_chat_cases():
        o = c["options"]
        tools = json.loads(o["tools"]) if o.get("tools") else None
        try:
            ids = encoder.render_tokens(
                to_reference_messages(c["messages"]), tools,
                add_generation_prompt=o["add_generation_prompt"],
                reasoning_effort=o["reasoning_effort"] or None,
                preserve_thinking=o["preserve_thinking"])
            c["ids"] = ids
        except ValueError as e:
            c["error"] = str(e)
        chat_cases.append(c)

    parse_cases = build_parse_cases(ref, enc_mod)

    data = {
        "meta": {"generator": "tools/gen_tokenizer_vectors.py", "tiktoken": tiktoken.__version__,
                 "python_unicode": unicodedata.unidata_version, "pat_str": ref.pat_str,
                 "gguf_vocab_check": counts, "readme_expected": README_EXPECTED},
        "encode_text": text_cases,
        "chat": chat_cases,
        "parse": parse_cases,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    n_err = sum("error" in c for c in chat_cases)
    print(f"wrote {args.out}: {len(text_cases)} encode_text ({len(raw)} invalid-utf8), "
          f"{len(chat_cases)} chat ({n_err} error cases), {len(parse_cases)} parse; "
          f"{os.path.getsize(args.out) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
