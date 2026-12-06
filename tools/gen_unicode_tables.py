#!/usr/bin/env python3
"""Generate src/unicode_tables.h: the character classes used by the Qwen4 pre-tokenizer.

The reference pre-tokenization regex (tokenization_qwen4.py ``pat_str``) is

    (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}
    | ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+

and is executed by tiktoken's Rust core (fancy-regex / regex crates), whose Unicode tables
may be a different Unicode version than Python's ``unicodedata``. To be exact we therefore
do NOT read ``unicodedata``: we *probe tiktoken itself*. In this regex \\p{L} and \\p{M} are
interchangeable (an M char in the optional prefix slot yields the same piece as if it were in
the letter run), so every code point falls into one of four classes:

    LM  (\\p{L} or \\p{M}),  N (\\p{N}),  WS (\\s = White_Space),  OTHER.

Probes, using a synthetic vocabulary of 256 single bytes plus the probe strings themselves
(tiktoken looks a whole pre-token piece up in the vocabulary first, so a probe string encodes
to exactly one token iff the regex produced it as a single piece):

    "a" + X  is one piece  <=>  X in LM
    "!" + X  is one piece  <=>  X in LM or OTHER   (for X not LM: X in OTHER)
    " " + X  is one piece  <=>  X in LM, OTHER or WS

We also probe which code points case-insensitively match the contraction letters.

Additionally emits Python's ``str.isspace`` set (used by ``str.strip`` in the chat encoder).

Usage:  python -I tools/gen_unicode_tables.py OUT_HEADER
Requires: tiktoken.
"""

import sys

import tiktoken

PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

MAX_CP = 0x110000
CHUNK = 0x8000


def is_surrogate(cp):
    return 0xD800 <= cp <= 0xDFFF


def probe(prefix: str, suffix: str = ""):
    """Return the set of code points X for which prefix+X is a single regex piece
    (when followed by `suffix`, the piece must be exactly prefix+X)."""
    result = set()
    base = {bytes([b]): b for b in range(256)}
    for lo in range(0, MAX_CP, CHUNK):
        cps = [cp for cp in range(lo, min(lo + CHUNK, MAX_CP)) if not is_surrogate(cp)]
        ranks = dict(base)
        probe_id = {}
        for cp in cps:
            s = (prefix + chr(cp)).encode("utf-8")
            if s not in ranks:
                ranks[s] = len(ranks)
            probe_id[cp] = ranks[s]
            if suffix:
                # If prefix+X+suffix is one piece, the whole-piece lookup must win; otherwise
                # BPE could rebuild the prefix+X token inside that larger piece.
                whole = (prefix + chr(cp) + suffix).encode("utf-8")
                if whole not in ranks:
                    ranks[whole] = len(ranks)
        enc = tiktoken.Encoding(
            name=f"probe{lo}", pat_str=PAT_STR, mergeable_ranks=ranks, special_tokens={}
        )
        suffix_ids = enc.encode_ordinary(suffix) if suffix else []
        for cp in cps:
            ids = enc.encode_ordinary(prefix + chr(cp) + suffix)
            if ids == [probe_id[cp]] + suffix_ids:
                result.add(cp)
    return result


def ranges(cps):
    out = []
    for cp in sorted(cps):
        if out and out[-1][1] + 1 == cp:
            out[-1][1] = cp
        else:
            out.append([cp, cp])
    return out


def emit_ranges(name, rs):
    lines = [f"static const uint32_t {name}[][2] = {{"]
    row = []
    for a, b in rs:
        row.append(f"{{0x{a:X},0x{b:X}}}")
        if len(row) == 6:
            lines.append("    " + ",".join(row) + ",")
            row = []
    if row:
        lines.append("    " + ",".join(row) + ",")
    lines.append("};")
    return "\n".join(lines)


def main():
    out_path = sys.argv[1]
    a_set = probe("a")
    bang_set = probe("!")
    space_set = probe(" ")
    all_cps = [cp for cp in range(MAX_CP) if not is_surrogate(cp)]
    lm = a_set
    # "\r" and "\n" join a preceding "!" through alternative 4's trailing [\r\n]*, so the "!"
    # probe cannot classify them; they are White_Space (and the scanner special-cases them).
    other = {cp for cp in all_cps if cp in bang_set and cp not in lm and cp not in (0x0A, 0x0D)}
    ws = {cp for cp in all_cps if cp in space_set and cp not in lm and cp not in other}
    num = {cp for cp in all_cps if cp not in lm and cp not in other and cp not in ws}
    # Sanity checks against well-known members.
    assert ord("A") in lm and ord("\u0301") in lm and ord("\u4e2d") in lm
    assert ord("7") in num and ord("\u0663") in num and ord("\u2167") in num
    assert all(ord(c) in ws for c in " \t\n\r\x0b\x0c\u3000\u00a0\u2028")
    assert ord("!") in other and ord("\U0001F600") in other

    # Contraction letters: which X make "'"+X a contraction piece (followed by "a")?
    # For X in LM, "'Xa" is split as "'X" + "a" only by the contraction alternative (otherwise
    # the letter run would absorb the "a"). (For OTHER X, "'X" is an alt-4 punctuation piece,
    # hence the intersection with LM.)
    contraction_single = sorted(probe("'", "a") & lm)
    # Contraction letters for the two-letter forms ('re 've 'll) are verified by test vectors.
    py_space = [cp for cp in all_cps if chr(cp).isspace()]

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("// GENERATED by tools/gen_unicode_tables.py -- do not edit.\n")
        f.write("// Character classes of the Qwen4 pre-tokenizer regex, probed from tiktoken "
                f"{tiktoken.__version__}\n")
        f.write(f"// (Python unicodedata {__import__('unicodedata').unidata_version} only used "
                "for str.isspace).\n")
        f.write("#pragma once\n#include <cstdint>\n\nnamespace q4::unicode {\n\n")
        f.write("// \\p{L} or \\p{M} (interchangeable in the pre-tokenizer regex)\n")
        f.write(emit_ranges("kLetterMark", ranges(lm)) + "\n\n")
        f.write("// \\p{N}\n")
        f.write(emit_ranges("kNumber", ranges(num)) + "\n\n")
        f.write("// \\s (Unicode White_Space as used by the regex engine)\n")
        f.write(emit_ranges("kWhiteSpace", ranges(ws)) + "\n\n")
        f.write("// Python str.isspace() (used by str.strip() in the chat encoder)\n")
        f.write(emit_ranges("kPySpace", ranges(py_space)) + "\n\n")
        f.write("// Code points X for which \"'X\" is a contraction ('s 't 'm 'd, case-insensitive)\n")
        f.write("static const uint32_t kContractionSingle[] = {"
                + ",".join(f"0x{c:X}" for c in contraction_single) + "};\n\n")
        f.write("}  // namespace q4::unicode\n")
    print(f"LM ranges {len(ranges(lm))}, N ranges {len(ranges(num))}, WS {sorted(ws)}, "
          f"contraction letters {[chr(c) for c in contraction_single]}")


if __name__ == "__main__":
    main()
