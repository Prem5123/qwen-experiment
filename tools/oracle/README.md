# Reference-logit oracle (development only)

This directory holds the sources of a **development-only** validation oracle. It is not part of the q4
product and nothing in the product links against it. It uses an unmodified upstream **llama.cpp** build
(an independent, established implementation of the `qwen4exp` architecture) on the exact same GGUF
files, so the q4 engine's logits can be checked against it.

Files:

| file | purpose |
|---|---|
| `dump_logits.cpp` | loads the model through libllama, evaluates a prompt, writes `Q4REF1` logits; optional per-node dump via `cb_eval` |
| `render_chat.cpp` | renders a one-message chat prompt with the GGUF's embedded Jinja template through llama.cpp's own chat code (libllama-common) |
| `q4ref.py` | reads / diffs `Q4REF1` files (`info`, `diff`: max-abs-diff, KL, argmax agreement); needs numpy |
| `compare_nodes.py` | compares two `--dump-nodes` directories node by node (e.g. whole-batch vs token-by-token) |
| `prompts/` | the exact prompt texts, rendered chat prompt and embedded chat template |
| `gen_prose.py` | deterministic generator of non-memorised English prose for the `long_gen` prompt |

All build products and dumps live in a scratch area (below: `$O`), never in this tree. `$P` below is the
root of this repository.

## 1. How llama.cpp was obtained

* Release **b13024** (commit `2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737`, published 2026-12-06 03:52 UTC).
  `qwen4exp` support was merged in PR #33626 as `74e7f44650e264c311e777cd894e24f9847dc050` on 2026-12-03;
  the GitHub compare API reports b13024 as 55 commits ahead / 0 behind that merge.
* Prebuilt macOS arm64 binaries (official release asset, nothing installed system-wide):
  `https://github.com/ggml-org/llama.cpp/releases/download/b13024/llama-b13024-bin-macos-arm64.tar.gz`
  sha256 `275b536fe986487c7f69520e4f1e7296069da98a462576ff74ea340c4ab42ad1`
* Public headers from the same tag (source archive; only `include/`, `ggml/include/`, `common/`, `vendor/` are used
  for compiling; `src/` was read to understand the model):
  `https://github.com/ggml-org/llama.cpp/archive/refs/tags/b13024.tar.gz`
  sha256 `7cf467cf5a62e9b272e9f0c2573c5d814e4814b97fcfe9ce7d540687f7342246`

```sh
O=/path/to/scratch/oracle            # anywhere outside the product tree
D=$O/dl-b13024; mkdir -p $D/bin $D/src; cd $D
curl -sSL -A "Mozilla/5.0" -o llama-bin.tar.gz https://github.com/ggml-org/llama.cpp/releases/download/b13024/llama-b13024-bin-macos-arm64.tar.gz
curl -sSL -A "Mozilla/5.0" -o src.tar.gz       https://github.com/ggml-org/llama.cpp/archive/refs/tags/b13024.tar.gz
shasum -a 256 *.tar.gz                    # compare with the values above
tar -xzf llama-bin.tar.gz -C bin && tar -xzf src.tar.gz -C src
B=$D/bin/llama-b13024                     # binaries + dylibs (libllama, libggml*, libllama-common)
L=$D/src/llama.cpp-b13024                 # headers
```

No install scripts are run; the dylibs are used in place via an rpath. The binaries are not quarantined when
fetched with curl.

## 2. Rebuilding the tools

Apple clang from the Command Line Tools is enough (no cmake needed):

```sh
SRC=$P/tools/oracle
mkdir -p $O/build
clang++ -std=c++17 -O2 -Wall -Wno-deprecated-declarations -I$L/include -I$L/ggml/include \
    $SRC/dump_logits.cpp -L$B -lllama -lggml -lggml-base -Wl,-rpath,$B -o $O/build/dump_logits
clang++ -std=c++17 -O2 -Wno-deprecated-declarations -I$L/include -I$L/ggml/include -I$L/common -I$L/vendor \
    $SRC/render_chat.cpp -L$B -lllama-common -lllama -lggml -lggml-base -Wl,-rpath,$B -o $O/build/render_chat
python3 -m venv $O/venv && $O/venv/bin/pip install numpy      # for q4ref.py / compare_nodes.py
```

`render_chat` uses C++ structs of libllama-common, so it must be compiled against the headers of the *same*
tag as the dylib. `dump_logits` only uses the C API.

### dump_logits options

```
dump_logits -m MODEL.gguf (--text-file F | --ids-file F) -o OUT.q4ref [options]
  --mode 0|1        0: full logits per position; 1: top-k per position + full last row
  --topk K          k for mode 1 (default 64)
  --ngl N           GPU layers, -1 = all (default). --ngl 0 = CPU only: empty device list, op_offload off
  --threads N       default: performance-core count (6 on M5 Pro)
  --batch N         tokens per llama_process call, 0 = whole prompt (default), 1 = token by token
  --ctx N           default n_tokens (llama.cpp rounds up to a multiple of 256)
  --fa auto|on|off  flash attention (default auto)
  --repack          allow CPU weight repacking (default off: it copies CPU weights into anonymous memory)
  --ids-out F       write the token ids
  --dump-nodes DIR  dump named graph nodes through cb_eval (works with any --batch; one set per decode call)
  --dump-all-nodes  also dump ggml's auto-named nodes (views, reshapes, node_N, cache views)
  --node-prefix P   dump only nodes whose name starts with P
  --nodes-from N    dump nodes only for decode calls with index >= N
  --kv-f32          keep the attention K/V cache in float32 (default: llama.cpp's f16)
  -v                show llama.cpp's log
```

For an exactness reference use `--fa off --kv-f32 --batch 1` (see §5a): that keeps the whole attention path in
float32. The defaults reproduce what a user of llama.cpp gets, including its half-precision steps.

* Text is tokenized with `llama_tokenize(..., add_special=true, parse_special=true)`: BOS/EOS are added only if
  the GGUF asks (this GGUF: `add_bos_token=false`, `add_eos_token=false`, so nothing is added), and special-token
  text such as `<|im_start|>` becomes the special id.
* Every token is marked as an output; logits are copied with `llama_get_logits_ith`.
* The context is `max(--ctx, n_tokens)` (one sequence, `n_batch = n_ubatch = --batch`). After evaluation the tool
  checks that the memory ends at position `n_tokens-1` and aborts if llama.cpp reduced the batch or the context, so
  there is no silent truncation or context shift (libllama itself never shifts; that is a common/CLI feature).
  `llama_memory_seq_pos_min` is not checked: this model uses hybrid memory and the recurrent part reports only the
  latest position.
* Exit code 2 if any logit is non-finite.

## 3. File format `Q4REF1` (little-endian)

```
char  magic[8]  = "Q4REF1\0\0"
u32   n_tokens, n_vocab, mode, k          (k = 0 in mode 0)
i32   tokens[n_tokens]
mode 0: f32 logits[n_tokens][n_vocab]      row i = distribution for token i+1 (predicted after position i)
mode 1: n_tokens x { i32 ids[k]; f32 vals[k] }   top-k sorted by value descending (ties: lower id first)
        f32 last_logits[n_vocab]           full logits of the final position
```

Node dumps: `DIR/index.tsv` with columns `seq, pos0, name, layer, op, type, ne0, ne1, ne2, ne3, file`
(`pos0` = first position of the decode call; `layer` = the `-N` suffix that llama.cpp's graph callback appends to
the name, -1 if none). Each file is raw f32 in ggml order (`ne0` fastest), non-contiguous views are gathered,
f16/bf16/int tensors converted to f32 (`type` keeps the original type). Names can repeat within one call
(e.g. `hc_combine-N` for both the attention and the FFN combine); `seq` gives graph order. "Named" means a name set
by the model's graph builder; with `--batch 1` the callback fires once per token.

## 4. Reference dumps

Model: `models/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf` (pass only the first split; llama.cpp loads the
second one, the 20.3 GiB n-gram table, automatically).

**Canonical references are computed token by token on the GPU (`--batch 1`, Metal, all layers offloaded).**
That configuration was chosen because whole-prompt evaluation in llama.cpp is batch-size dependent (see §5);
token-by-token results are bit-reproducible across runs.

```sh
M=$P/models/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf
R=$O/ref; mkdir -p $R/selfcheck; SRC=$P/tools/oracle

# prompts: short_text.txt, code.txt, nodes.txt (no trailing newline except code.txt) are kept in ./prompts/
cp $SRC/prompts/short_text.txt $SRC/prompts/code.txt $SRC/prompts/nodes.txt $R/
$O/build/render_chat $M "Explain why the sky is blue in two sentences." $R/chat.txt $R/chat_template.jinja
#   (should be byte-identical to prompts/chat.txt and prompts/chat_template.jinja)
#   long.txt: GPLv3 text up to (not including) "  7. Additional Terms.", from
#   /opt/homebrew/Cellar/libksba/1.8.0/COPYING.GPLv3 (sha256 0abbff81...a58cf; identical to https://www.gnu.org/licenses/gpl-3.0.txt)
python3 -I -c "s=open('/opt/homebrew/Cellar/libksba/1.8.0/COPYING.GPLv3').read(); open('$R/long.txt','w').write(s[:s.index('  7. Additional Terms.')].rstrip()+'\n')"
python3 -I $SRC/gen_prose.py 34 1234 > $R/long_gen.txt

for n in short_text chat code nodes; do
  $O/build/dump_logits -m $M --text-file $R/$n.txt -o $R/$n.q4ref --ids-out $R/$n.ids --batch 1
done
for n in long long_gen; do
  $O/build/dump_logits -m $M --text-file $R/$n.txt -o $R/$n.q4ref --ids-out $R/$n.ids --mode 1 --topk 64 --batch 1
done
$O/build/dump_logits -m $M --text-file $R/nodes.txt -o $R/nodes/nodes_cb.q4ref --batch 1 --dump-nodes $R/nodes
```

| dump | mode | tokens | notes |
|---|---|---|---|
| `short_text.q4ref` | 0 | 44 | raw text, no template |
| `chat.q4ref` | 0 | 33 | rendered prompt in `chat.txt` (template in `chat_template.jinja`) |
| `code.q4ref` | 0 | 151 | Python source |
| `long.q4ref` | 1, k=64 | 3846 | GPLv3 prose (heavily memorised by the model: top-1 = next token 99.8%) |
| `long_gen.q4ref` | 1, k=64 | 4407 | generated, non-memorised prose (top-1 ≈ 80% past 512 tokens) |
| `nodes.q4ref` + `nodes/` | 0 | 6 | 13452 node files (6 decode calls x 2242 named nodes), ~930 MB |

Self-check / comparison material in `ref/selfcheck/`: `*.batched.q4ref` (whole prompt in one call; long ones
with `--batch 512`, llama.cpp's default ubatch), `short_text.cpu.q4ref` (`--ngl 0`), `short_text.gpu_b1.q4ref`,
`short_text.gpu_run1.q4ref`, `nodes.batched/` (whole-batch node dump of the 6-token prompt),
`st17.b0/b1.q4ref` (17-token prefix of short_text).

Rendered chat prompt (`enable_thinking` defaults to true in llama.cpp, which the template maps to effort "high";
the system line comes from the template itself, not from llama.cpp):
```
<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nExplain why the sky is blue in two sentences.<|im_end|>\n<|im_start|>assistant\n<think>
```
(no newline after `<think>`). The C-API `llama_chat_apply_template` (no Jinja) does *not* reproduce it; only the
Jinja path in libllama-common does.

## 5. Oracle noise floor (short_text, 44 tokens)

| A vs B | max abs diff | KL mean / max | argmax |
|---|---|---|---|
| GPU whole batch, run 1 vs run 2 | 0 | 0 / 0 | 44/44 |
| GPU whole batch vs GPU one token per call | 1.70 | 5.0e-3 / 3.9e-2 | 43/44 |
| GPU whole batch vs CPU whole batch | 2.12 | 1.0e-2 / 1.4e-1 | 43/44 |
| GPU one token per call vs CPU whole batch | 2.09 | 8.1e-3 / 9.9e-2 | 42/44 |

Why the batched GPU path differs: whole-batch and token-by-token agree to ~1e-6 for ubatches of up to 16 tokens
and diverge from 17 tokens on. Above 16 rows Metal switches matmuls from the few-row f32 kernels
(`GGML_METAL_MMA_ROWS_MAX = 16`) to `kernel_mul_mm`, which stages weights *and activations* in half precision in
threadgroup memory. In the 17-token node comparison the first node that differs is the first matmul
(`hc_gate-0`, rel. error 1.2e-3 = fp16 rounding); that noise flips MoE top-8 expert choices
(first in layer 4, then 1–4 tokens per layer), which gives the O(1) logit differences at a few positions
(2, 8+). The CPU path differs for the analogous reason (ggml-cpu quantizes activations to q8 for the quantized
matmuls). The node-dump callback itself changes final logits by only ~1e-4 (fused ops are split).

## 5a. Half precision in the token-by-token GPU path, and the float32 references

The canonical dumps of §4 (GPU, `--batch 1`, defaults) still contain half-precision arithmetic, which showed up
when the q4 engine (float32 throughout) was compared against them: mean KL 1e-8..3e-5 with isolated positions
at 1e-4..3e-3. Two sources were identified, both in llama.cpp's Metal backend, neither in the model:

1. **Flash attention.** With `--fa auto` the Metal flash-attention kernel works on an f16 K/V cache and in half
   precision. The error (~1e-3 relative on attention outputs) is harmless most of the time but occasionally
   flips a near-tied MoE top-8 choice (e.g. chat prompt, position 10, layer 36: router margin 2.8e-5), and one
   flipped expert changes the logits by O(0.1..1) at that position. `--fa off --kv-f32` removes it.
2. **Sparse-attention block selection (lightning indexer).** `kernel_lightning_indexer` (ggml-metal
   `kernels/fa_aux.metal`) stages the indexer queries and pooled keys in half precision. Recomputing the scores
   in float32 from the oracle's own dumped `q`/`k` nodes differs from the oracle's scores by 1.5e-3..2.5e-3
   (q4: ~1e-6). This only matters once a prefix has more blocks than the budget (context > 2048 tokens: first
   selecting position 2051), where it flips near-tied blocks at the top-512 cut. There is no switch for it.

Float32 references (`$R/f32attn/`), produced with

```sh
for n in short_text chat code; do
  $O/build/dump_logits -m $M --ids-file $R/$n.ids -o $R/f32attn/$n.q4ref --batch 1 --fa off --kv-f32
done
for n in long long_gen; do
  $O/build/dump_logits -m $M --ids-file $R/$n.ids -o $R/f32attn/$n.q4ref --mode 1 --topk 64 --batch 1 --fa off --kv-f32
done
```

Against these, q4 (`tests/eval_ids` + `tests/compare_ref`) gives, for float32 kernels, the 24-bit fixed-point
kernels and 32-token batches alike:

| prompt | tokens | mean KL | max KL | max abs logit diff | top-1 |
|---|---|---|---|---|---|
| short_text | 44 | 0.6e-12..1.1e-12 | 4.4e-12 | < 5e-5 | 44/44 |
| chat | 33 | 1.7e-12..1.9e-12 | 1.1e-11 | < 5e-5 | 33/33 |
| code | 151 | 2.4e-13..3.3e-13 | 1.1e-11 | 1e-4 | 151/151 |

On `long_gen` (4407 tokens) q4's fixed-point path agrees with the float32 reference to |dlogit| <= 0.004 over
the first 2000 tokens (top-1 1999/2000). q4's float32 single-token path does the same up to position 1581, where
a near-tied discrete choice resolves the other way; from there the two q4 paths differ from each other by up to
~1 logit at isolated positions while agreeing on the top-1 token at all 4407 positions. The model is chaotic
with respect to round-off once top-k choices (8 of 256 experts, 512 of the attention blocks) are near-tied, so
no two float32 implementations can be expected to agree more closely than that on long inputs.

Beyond 2048 tokens the reference itself carries the half-precision indexer noise of item 2 (differences of
2..6 logits at isolated positions, top-1 agreement ~98.5 %), so agreement there is limited by the oracle. The
selection logic was checked separately: same block-set sizes, same onset position, queries and pooled keys
equal to ~5e-5.

## 6. Baseline speed (b13024, M5 Pro 48 GB)

Exact commands (`B` = binary dir, `M` = model):
```sh
$B/llama-bench -m $M -p 50 -n 200 -r 3 -o md                                    # GPU (Metal), all layers
$B/llama-bench -m $M -p 50 -n 200 -r 3 -ngl 0 -dev none -nopo 1 --repack 0 -t 6,10 -o md   # CPU only
$B/llama-cli -m $M -f prompt.txt -n 200 --temp 0 --ignore-eos -st --simple-io -c 4096      # real prompt (55 tok after template)
$B/llama-cli -m $M -f prompt.txt -n 200 --temp 0 --ignore-eos -st --simple-io -c 4096 --spec-type draft-mtp
$B/llama-server -m $M -c 4096 --spec-type draft-mtp -np 1 --port 18731   # + one /v1/chat/completions request, temperature 0, max_tokens 200
```
prompt.txt = "The old lighthouse keeper climbed the spiral stairs every evening at dusk, carrying a brass lantern.
Write a short story about what he saw from the top one night." llama-bench decodes synthetic tokens
without any sampler; the CLI/server runs use temperature 0 (greedy). Prompt file: `prompts/bench_prompt.txt`.

| config | prompt processing | generation |
|---|---|---|
| llama-bench GPU pp50 / tg200 | 370–393 t/s | 40–53 t/s (run-to-run spread, see notes) |
| llama-bench CPU 10 threads | 64.8 ± 1.3 t/s | 37.0 ± 0.9 t/s |
| llama-bench CPU 6 threads | 14.8 ± 1.7 t/s | 28.3 ± 4.4 t/s |
| llama-cli GPU, real prompt | 237 t/s | 53.2 t/s |
| llama-cli GPU + MTP (`--spec-type draft-mtp`) | 151 t/s | 57.2 t/s (identical text) |
| llama-server GPU + MTP | – | 60.5 t/s, draft acceptance 43.6 % (112/257), mean accepted length 2.30 |

Prompt processing on the GPU grows strongly with the prompt length (the rows above use ~50-token prompts, where
fixed costs dominate):

| config | prompt processing |
|---|---|
| `llama-bench -p 75,256,1321 -n 0 -r 3` (GPU) | pp75 512 ± 6 t/s, pp256 1011 ± 18 t/s, pp1321 1212 ± 2 t/s |
| `llama-cli -f <1321-token prompt> -n 8 --temp 0 -st --simple-io -c 4096 --reasoning off` (GPU) | 1067–1080 t/s |

Do not use CPU repacking (`--repack 1`, the llama-bench default) on this 48 GB machine: it copies the ~27 GB of CPU
weights into anonymous memory and the machine starts swapping.
