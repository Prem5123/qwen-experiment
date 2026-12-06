# q4 — a from-scratch inference engine for Qwen4-35B-A3B on Apple Silicon

`q4` runs the Qwen4-35B-A3B language model locally on a Mac. It is a self-contained C++20 program
(about 8,000 lines plus tests, no dependencies beyond the C++ standard library and macOS system
headers): its own GGUF reader, tokenizer and chat template, quantized kernels, thread pool,
sampler and CLI. No existing inference engine or BLAS is linked into it.

The two design goals were, in this order:

1. **Quality.** The engine computes exactly what the model defines. Weights are the best
   quantization that fits this machine (Unsloth `UD-Q6_K_XL`: 8-bit dense layers, 6-bit experts),
   activations are never approximated, and the logits were verified against an independent
   implementation to float32 round-off (see [Validation](#validation)).
2. **Speed.** Everything else is organised around the one resource that limits this model on this
   hardware: memory bandwidth for generation, matrix-multiply throughput for prompt reading.

## Quick start

```sh
python3 tools/download_model.py      # 52 GB, from unsloth/Qwen4-35B-A3B-GGUF, SHA-256 verified
make                                 # needs the Xcode command line tools (Apple clang)
./build/q4                           # interactive chat
./build/q4 -p "Why is the sky blue?" # one question
./build/q4 --bench 128               # speed test
```

Useful options (`./build/q4 --help` lists all of them):

| option | meaning |
|---|---|
| `--effort xhigh\|high\|low\|off` | reasoning effort (default `high`; `off` answers without thinking) |
| `-s TEXT` | system message |
| `-f FILE` | read the question from a file (stdin works too: `q4 < question.txt`) |
| `--temp`, `--top-k`, `--top-p`, `--min-p`, `--presence-penalty`, `--seed` | sampling; the defaults are the model's recommended settings for each mode |
| `--hide-thinking` | print only the answer |
| `--exact` | float32 arithmetic in every kernel instead of the 24-bit fixed-point activations (same results to round-off, about 20 % slower) |
| `-t N` | threads (default: all performance cores but two) |
| `--batch N` | most tokens per pass when reading a prompt (default 1024) |
| `--profile` | per-component time breakdown |

In the chat, `/reset` clears the conversation, `/effort LEVEL` changes the reasoning effort,
`/exit` quits, Ctrl-C stops a reply. Earlier turns are kept in the model's state, so each new turn
only costs its own tokens.

The model is text + vision; `q4` implements the text path. The vision tower and the model's
multi-token-prediction block are not used (see [Not implemented](#not-implemented)).

## Performance

Measured on the development machine (Apple M5 Pro: 6 "super" + 12 performance cores, 48 GB),
`UD-Q6_K_XL` weights, 16 threads, greedy decoding of a fixed prompt (`q4 --bench`), machine
otherwise idle.

| | q4 (CPU) | llama.cpp b13024 (Metal GPU) |
|---|---|---|
| generation | 56–57 tokens/s | 53–55 tokens/s (57–60 with its speculative decoding) |
| generation with `--exact` | 45–46 tokens/s | – |
| prompt reading, 75-token prompt | 200 tokens/s | 510 tokens/s |
| prompt reading, 1,300-token prompt | 265–280 tokens/s | 1,070–1,210 tokens/s |

Generation is where this engine is ahead: it is limited by memory bandwidth, which the CPU cores
use as well as the GPU does. Prompt reading is limited by raw multiply-add throughput, and there
the GPU has about three times the capacity of the CPU's matrix unit, so llama.cpp's GPU path
reads long prompts about four times faster than `q4` does today. For reference, llama.cpp's CPU
backend on this machine generates 37 tokens/s and reads prompts at 65 tokens/s.

The comparison column is llama.cpp release b13024 (the first release with this architecture) on
the same machine and files, with its Metal GPU backend; it was used during development as a
baseline and as a validation oracle only (`tools/oracle/README.md` has the exact commands).

Where a generated token's time goes (`--profile`): the model reads about 3.4 GB of weights per
token (2.5 GB of 8-bit dense matrices, 0.83 GB for the 8 selected experts per layer, 0.08 GB of
float32 routers), and the machine can deliver roughly 240 GB/s to the CPU cores, so the floor for
this quantization is about 14 ms per token. The engine is within about 25 % of that floor; the
rest is the 6-bit expert kernel (compute-bound), about 400 short parallel sections per token, and
the recurrent state updates.

## How it works

### The model

Qwen4-35B-A3B (`qwen4exp`) is not a plain transformer. Each of the 40 layers consists of

* a **hyper-connection** read: the residual is four parallel streams of width 2048; every block
  reads a learned, input-dependent mix of the normalised streams (a rank-256 bottleneck network)
  and writes its output back with per-stream gains;
* a sequence mixer: three out of four layers use a **Gated DeltaNet** (a linear-attention
  recurrence with a fixed-size associative memory per head, updated by a delta rule), every
  fourth layer uses **Qwen Sparse Attention** (attention over at most 2048 positions, chosen
  per token by a cheap "indexer" that scores 4-token blocks);
* a **mixture of experts**: a router picks 8 of 256 experts per token, plus one shared expert.

One layer also injects hashed bigram/trigram embeddings looked up in a 160-million-row table
(20 GB on disk, read on demand). Only 3 of the 35 billion parameters are active per token, which
is what makes the model fast, and also what makes it sensitive: the router's top-8 choice and the
indexer's block choice are discrete, so tiny numerical differences can flip a near-tie.

### Engine design

* **Weights stay in their GGUF block formats** (memory-mapped) and are decoded inside the kernels.
  Nothing is repacked, so the engine starts in a fraction of a second and the 52 GB of files never
  need to fit in RAM twice.
* **Generation is a memory-bandwidth problem**, so each product is one sequential pass over its
  weight rows with as little work per byte as possible. Activations are converted once per
  product to a 24-bit fixed-point form (three signed/unsigned 8-bit planes with per-block
  scales); the kernels then use integer dot-product instructions (SDOT/USDOT) on the raw 8-bit
  and 6-bit weights and combine the planes exactly. The rounding error of this form is the same
  size as float32's own, so the results agree with the pure float32 path (`--exact`) to
  round-off while running about 20 % faster.
* **A purpose-built thread pool** (`src/threadpool.cpp`): a token is about 400 parallel sections
  of 10–100 µs, so workers wait in a low-power spin (WFE on a cache line) and start within
  ~0.3 µs. Each thread owns a contiguous slice of a matrix and steals from the others only at the
  end, so every core reads one long sequential stream and claiming a task touches no shared
  cache line. A section can name the matrix the *next* one will read; cores that finish early
  start pulling it into the cache while the main thread does its serial work.
* **Serial work is folded into the parallel sections** where the data already is: normalising and
  converting the residual streams, gating and averaging them, the experts' activation function
  and the write-back into the streams all run on the cores that just produced their inputs.
* **Prompt reading is a matrix-multiply problem**: the prompt is processed in passes of up to
  1,024 tokens, with the tokens that routed to the same expert evaluated together. Wide
  products run on the chip's matrix unit (SME2, `src/kernels_sme.cpp`): weight rows are decoded
  and transposed into 64-row panels with NEON, a streaming-mode loop accumulates 16×16 outer
  products (FMOPA) into the four ZA tiles, and the partial sums of every 128 columns are combined
  in double precision, which keeps the error at float32 round-off. This is about 2.4× the
  throughput of the NEON batch kernel (1.2 against 0.5 trillion multiply-adds per second); narrow
  batches, where a 16-vector tile would be mostly empty, stay on NEON. Attention is batched the
  same way: the queries of all heads that share a key/value head form one product against the
  key cache, the score rows are turned into weights in place, and the weights multiply the value
  cache as a second product.
* **The DeltaNet memory update** (a rank-one write and a read of a 128×128 state per head and
  token) walks the state in 16-column blocks so its sums stay in registers, and the same pass
  already answers the next token's key, so a batch touches each state once per token.
* **Exact state handling**: the DeltaNet memories, convolution histories, attention caches and
  indexer blocks can be snapshotted and restored, which is how the chat rewinds when the template
  re-renders an earlier turn.

### Source layout

| file | contents |
|---|---|
| `src/gguf.*` | GGUF reader (memory-mapped, split files) |
| `src/tokenizer.*` | byte-level BPE tokenizer, chat template, streaming response parser (reasoning / answer / tool calls) |
| `src/kernels.*` | quantized matrix products (Q8_0, Q6_K and the other GGUF block types), fixed-point activation kernels, vector helpers |
| `src/kernels_sme.cpp` | batched products on the SME matrix unit (prompt reading) |
| `src/threadpool.*` | the fork/join pool described above |
| `src/model.*` | weights binding and the forward pass (single-token and batched), state snapshots |
| `src/sampler.*` | penalties, temperature, top-k / top-p / min-p |
| `src/main.cpp` | CLI: chat, one-shot, benchmark |
| `tests/` | kernel tests against a float64 reference, tokenizer tests against the reference implementation's vectors, thread-pool stress test, logit comparison tools |
| `tools/` | model downloader, test-vector generators, and the development-only oracle (`tools/oracle/`) |

## Validation

`make tests` builds the test programs:

```sh
./build/tests/test_kernels      # every kernel vs a float64 reference, on real and synthetic tensors
./build/tests/test_tokenizer    # tokenizer and chat template vs reference vectors
./build/tests/test_threadpool   # every task runs exactly once, 1..40 threads
./build/tests/selfcheck -m models/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf
                                # the four evaluation paths (float32, fixed-point, NEON batch,
                                # SME batch) against each other on a 258-token text
```

End-to-end, the logits were compared with llama.cpp b13024 evaluating the same token ids on the
same GGUF files, configured for float32 attention (`tools/oracle/README.md`, §5a):

| prompt | tokens | mean KL divergence | max abs logit difference | same top-1 token |
|---|---|---|---|---|
| short text | 44 | 1e-12 | < 5e-5 | 44 / 44 |
| chat prompt | 33 | 2e-12 | < 5e-5 | 33 / 33 |
| Python source | 151 | 3e-13 | 1e-4 | 151 / 151 |

The same figures hold for the float32 kernels, the fixed-point kernels and batched prompt
reading (NEON and SME). On a 4,407-token text the default kernels agree to |Δlogit| ≤ 0.004 over the first
2,000 tokens; beyond 2,048 tokens the reference implementation's own half-precision
block selection on the GPU becomes the larger error, and the comparison is limited by it.

Two findings from this work are worth knowing if you compare engines for this model:

* llama.cpp's default GPU path computes attention and the sparse-attention block scores in half
  precision. That is normally harmless, but because expert routing is discrete it changes the
  logits by 0.1–1 at an occasional position. `q4` keeps everything in float32.
* The model amplifies round-off on long inputs: two float32 evaluation orders of the same
  engine drift apart after ~1,600 tokens (by up to a logit at isolated positions, with the same
  top-1 token everywhere). No two implementations will agree more closely than that.

## Not implemented

* The vision tower (image input).
* Multi-token-prediction speculative decoding. The model ships a draft head for it; on this
  bandwidth-bound design a two-token pass costs 1.5× a one-token pass, and llama.cpp's own
  use of the draft head accepted 44 % of its drafted tokens on the test prompt, so the gain would
  be a few percent at best.
* A GPU backend. The CPU cores and the GPU share the same memory bandwidth, which is the limit
  for generation, so a GPU path would not generate faster; it would read prompts faster (see
  the performance table).
* An HTTP server.

The engine is tuned for, and has only been run on, Apple Silicon with the M5 generation's
instruction set (`-mcpu=native`). The SME path is selected at run time when the CPU reports
SME2 with 512-bit streaming vectors; otherwise prompt reading uses the NEON batch kernel.
