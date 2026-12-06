// q4 — command-line front end: interactive chat, one-shot prompts and a benchmark.
#include <dirent.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "model.h"
#include "sampler.h"
#include "tokenizer.h"

using namespace q4;

namespace {

std::atomic<int> g_interrupts{0};
void on_sigint(int) {
    if (g_interrupts.fetch_add(1) >= 2) _exit(130);  // third Ctrl-C: give up immediately
}

struct Args {
    std::string model;
    std::string prompt, prompt_file, system;
    std::string effort = "high";
    int threads = 0;
    int max_tokens = 0;  // 0 = until end of turn (bounded by the context length)
    bool raw = false;
    bool hide_thinking = false;
    bool no_color = false;
    bool stats = true;
    bool mlock = false;
    bool warm = true;
    bool no_preserve_thinking = false;
    int bench = 0;
    bool profile = false;
    bool exact = false;
    int batch = 0;  // 0 = engine default
    // sampling; negative / NaN means "use the recommended value for the mode"
    float temp = -1, top_p = -1, min_p = 0, presence = -1, repetition = 1.0f;
    int top_k = -1;
    uint64_t seed = 0;
};

void usage() {
    std::fputs(
        "q4 - a from-scratch inference engine for Qwen4-35B-A3B (GGUF weights)\n"
        "\n"
        "usage: q4 [-m MODEL.gguf] [options]            interactive chat\n"
        "       q4 [-m MODEL.gguf] -p \"question\"        answer once and exit\n"
        "       q4 [-m MODEL.gguf] --bench 128          measure speed\n"
        "\n"
        "model:\n"
        "  -m, --model PATH        first GGUF file (split siblings are found automatically;\n"
        "                          default: the model in ./models)\n"
        "  -t, --threads N         worker threads (default: tuned for this machine)\n"
        "      --mlock             pin the weights in RAM\n"
        "      --no-warm           do not pre-read the weights in the background\n"
        "      --exact             float32 arithmetic in every kernel (default: 24-bit fixed-point\n"
        "                          activations in the generation kernels: ~20% faster, and the\n"
        "                          results agree with --exact to float32 round-off)\n"
        "      --batch N           most tokens per pass when reading a prompt (default 1024)\n"
        "prompting:\n"
        "  -p, --prompt TEXT       one-shot user message\n"
        "  -f, --file PATH         read the one-shot message from a file\n"
        "  -s, --system TEXT       system message\n"
        "      --effort LEVEL      reasoning effort: xhigh | high (default) | low | off\n"
        "      --raw               plain text completion, no chat template\n"
        "      --no-preserve-thinking   drop earlier reasoning from the chat history\n"
        "generation:\n"
        "  -n, --max-tokens N      stop after N generated tokens\n"
        "      --temp T            temperature (0 = greedy; default 1.0 thinking / 0.7 with effort off)\n"
        "      --top-k K           default 20\n"
        "      --top-p P           default 0.95 thinking / 0.8 with effort off\n"
        "      --min-p P           default 0 (off)\n"
        "      --presence-penalty X   default 0 thinking / 1.5 with effort off\n"
        "      --repeat-penalty X  default 1.0 (off)\n"
        "      --seed N            random seed (default: random)\n"
        "output:\n"
        "      --hide-thinking     do not print the reasoning\n"
        "      --no-color          no ANSI colours\n"
        "      --no-stats          do not print speed statistics\n"
        "      --profile           print a per-component time breakdown\n"
        "      --bench N           benchmark: prefill a fixed prompt, then generate N tokens greedily\n",
        stderr);
}

bool parse_args(int argc, char** argv, Args& a) {
    for (int i = 1; i < argc; i++) {
        std::string s = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) fatal("missing value for %s", s.c_str());
            return argv[++i];
        };
        if (s == "-h" || s == "--help") { usage(); return false; }
        else if (s == "-m" || s == "--model") a.model = val();
        else if (s == "-t" || s == "--threads") a.threads = std::stoi(val());
        else if (s == "-p" || s == "--prompt") a.prompt = val();
        else if (s == "-f" || s == "--file") a.prompt_file = val();
        else if (s == "-s" || s == "--system") a.system = val();
        else if (s == "--effort") a.effort = val();
        else if (s == "--raw") a.raw = true;
        else if (s == "--no-preserve-thinking") a.no_preserve_thinking = true;
        else if (s == "-n" || s == "--max-tokens") a.max_tokens = std::stoi(val());
        else if (s == "--temp") a.temp = std::stof(val());
        else if (s == "--top-k") a.top_k = std::stoi(val());
        else if (s == "--top-p") a.top_p = std::stof(val());
        else if (s == "--min-p") a.min_p = std::stof(val());
        else if (s == "--presence-penalty") a.presence = std::stof(val());
        else if (s == "--repeat-penalty") a.repetition = std::stof(val());
        else if (s == "--seed") a.seed = std::stoull(val());
        else if (s == "--hide-thinking") a.hide_thinking = true;
        else if (s == "--no-color") a.no_color = true;
        else if (s == "--no-stats") a.stats = false;
        else if (s == "--profile") a.profile = true;
        else if (s == "--exact") a.exact = true;
        else if (s == "--batch") a.batch = std::stoi(val());
        else if (s == "--mlock") a.mlock = true;
        else if (s == "--no-warm") a.warm = false;
        else if (s == "--bench") a.bench = std::stoi(val());
        else { std::fprintf(stderr, "unknown option %s (try --help)\n", s.c_str()); return false; }
    }
    if (a.effort != "xhigh" && a.effort != "high" && a.effort != "low" && a.effort != "off") {
        std::fprintf(stderr, "--effort must be one of xhigh, high, low, off\n");
        return false;
    }
    return true;
}

// Finds the first part of a model in a "models" directory next to the working directory or
// next to the executable.
std::string find_default_model(const char* argv0) {
    std::vector<std::string> dirs = {"models"};
    std::string exe = argv0;
    size_t slash = exe.rfind('/');
    if (slash != std::string::npos) {
        dirs.push_back(exe.substr(0, slash) + "/models");
        dirs.push_back(exe.substr(0, slash) + "/../models");
    }
    for (const std::string& d : dirs) {
        DIR* dir = opendir(d.c_str());
        if (!dir) continue;
        std::vector<std::string> names;
        while (dirent* e = readdir(dir)) {
            std::string n = e->d_name;
            if (n.size() > 5 && n.compare(n.size() - 5, 5, ".gguf") == 0) names.push_back(n);
        }
        closedir(dir);
        std::sort(names.begin(), names.end());
        for (const std::string& n : names)
            if (n.find("-00001-of-") != std::string::npos) return d + "/" + n;
        for (const std::string& n : names)
            if (n.find("-of-") == std::string::npos) return d + "/" + n;
    }
    return "";
}

SamplerParams sampler_params(const Args& a, bool thinking) {
    // Recommended settings from the model card.
    SamplerParams p;
    p.temperature = a.temp >= 0 ? a.temp : (thinking ? 1.0f : 0.7f);
    p.top_p = a.top_p >= 0 ? a.top_p : (thinking ? 0.95f : 0.8f);
    p.top_k = a.top_k >= 0 ? a.top_k : 20;
    p.min_p = a.min_p;
    p.presence_penalty = a.presence >= 0 ? a.presence : (thinking ? 0.0f : 1.5f);
    p.repetition_penalty = a.repetition;
    p.seed = a.seed;
    return p;
}

void print_profile(const Profile& p) {
    const double tot = p.total();
    if (tot <= 0 || p.tokens == 0) return;
    auto row = [&](const char* name, double v) {
        std::fprintf(stderr, "  %-34s %7.2f ms/token  %5.1f%%\n", name, 1e3 * v / p.tokens, 100.0 * v / tot);
    };
    std::fprintf(stderr, "time per token over %llu tokens (%.2f ms total):\n", (unsigned long long)p.tokens,
                 1e3 * tot / p.tokens);
    row("embedding", p.embed);
    row("n-gram embeddings (PLE)", p.ple);
    row("hyper-connection mixers", p.hc);
    row("DeltaNet projections + conv", p.gdn_proj);
    row("DeltaNet state update", p.gdn_state);
    row("DeltaNet output projection", p.gdn_out);
    row("attention projections + indexer", p.attn_proj);
    row("attention scores + mix", p.attn_core);
    row("attention output projection", p.attn_out);
    row("MoE router + shared expert in", p.moe_route);
    row("MoE expert gate/up", p.moe_exp);
    row("MoE expert down", p.moe_down);
    row("output head", p.head);
}

struct Stats {
    size_t n_prompt = 0, n_gen = 0;
    double t_prompt = 0, t_gen = 0;
};

// One conversation's inference state plus the bookkeeping that lets consecutive prompts reuse
// everything that has already been evaluated.
struct Session {
    const Model& model;
    Context ctx;
    std::vector<int32_t> fed;  // tokens evaluated so far
    std::shared_ptr<const Context::Snapshot> snap;  // state right after the last prompt
    size_t snap_n = 0;
    std::vector<float> logits;

    Session(const Model& m, ThreadPool& tp) : model(m), ctx(m, tp), logits(m.cfg().n_vocab) {}

    // Brings the context to exactly `prompt` and leaves the next-token logits in `logits`.
    void sync(const std::vector<int32_t>& prompt, Stats& st) {
        size_t cp = 0;
        while (cp < fed.size() && cp < prompt.size() && fed[cp] == prompt[cp]) cp++;
        if (cp < fed.size() || cp == prompt.size()) {
            // The new prompt diverges from what was generated (the chat template normalises
            // whitespace in earlier turns): rewind to the previous prompt if it is a prefix.
            if (snap && snap_n <= cp && snap_n < prompt.size() && ctx.restore(*snap)) {
                fed.resize(snap_n);
            } else {
                ctx.reset();
                fed.clear();
                snap.reset();
            }
        }
        const size_t n_new = prompt.size() - fed.size();
        const double t0 = now_sec();
        ctx.eval(prompt.data() + fed.size(), n_new, logits.data());
        st.t_prompt = now_sec() - t0;
        st.n_prompt = n_new;
        fed = prompt;
        snap = ctx.save();
        snap_n = fed.size();
    }

    void feed(int32_t token) {
        ctx.eval(token, logits.data());
        fed.push_back(token);
    }

    void clear() {
        ctx.reset();
        fed.clear();
        snap.reset();
    }
};

struct Style {
    const char* dim = "";
    const char* bold = "";
    const char* reset = "";
};

// Generates one assistant turn, streaming it to stdout. Returns the parsed message.
ChatMessage generate_chat(Session& s, const Tokenizer& tok, const Args& a, bool thinking, const Style& sty,
                          Stats& st) {
    Sampler sampler(sampler_params(a, thinking), s.model.cfg().n_vocab);
    ResponseParser parser(tok, thinking);
    const uint64_t ctx_limit = s.model.cfg().n_ctx_train;
    bool printed_reasoning = false, printed_content = false, in_dim = false;
    auto show = [&](const ResponseParser::Piece& pc) {
        if (pc.text.empty()) return;
        if (pc.kind == ResponseParser::Kind::Reasoning) {
            if (a.hide_thinking) return;
            if (!in_dim) { std::fputs(sty.dim, stdout); in_dim = true; }
            std::fputs(pc.text.c_str(), stdout);
            printed_reasoning = true;
        } else {
            if (in_dim) { std::fputs(sty.reset, stdout); in_dim = false; }
            if (printed_reasoning && !printed_content) std::fputs("\n\n", stdout);
            std::fputs(pc.text.c_str(), stdout);
            printed_content = true;
        }
        std::fflush(stdout);
    };
    ResponseParser::Kind open_channel = thinking ? ResponseParser::Kind::Reasoning : ResponseParser::Kind::Content;
    const double t0 = now_sec();
    bool ended = false;
    while (!ended) {
        if (g_interrupts.load() > 0) break;
        if (a.max_tokens > 0 && st.n_gen >= static_cast<size_t>(a.max_tokens)) break;
        if (s.fed.size() + 1 >= ctx_limit) break;
        const int32_t id = sampler.sample(s.logits.data());
        sampler.accept(id);
        st.n_gen++;
        ResponseParser::Piece pc = parser.push(id);
        if (pc.kind == ResponseParser::Kind::End || parser.done()) {
            // An end-of-turn token closes the open channel; its text (if any) still belongs to it.
            pc.kind = open_channel;
            show(pc);
            ended = true;
            break;
        }
        if (pc.kind == ResponseParser::Kind::Reasoning || pc.kind == ResponseParser::Kind::Content) open_channel = pc.kind;
        show(pc);
        s.feed(id);
    }
    if (!ended) {
        ResponseParser::Piece pc = parser.finish();
        pc.kind = open_channel;
        show(pc);
    }
    if (in_dim) std::fputs(sty.reset, stdout);
    st.t_gen = now_sec() - t0;

    ChatMessage msg;
    msg.role = "assistant";
    msg.content = parser.content();
    msg.reasoning_content = parser.reasoning();
    msg.tool_calls = parser.tool_calls();
    if (!msg.tool_calls.empty() && !a.hide_thinking) {
        for (const ToolCall& tc : msg.tool_calls)
            std::printf("\n%s[tool call] %s %s%s", sty.dim, tc.name.c_str(), tc.arguments_json.c_str(), sty.reset);
    }
    std::fputs("\n", stdout);
    std::fflush(stdout);
    return msg;
}

void print_stats(const Stats& st, const Style& sty) {
    std::fprintf(stderr, "%s[prompt: %zu tokens, %.1f tok/s | generated: %zu tokens, %.1f tok/s]%s\n", sty.dim,
                 st.n_prompt, st.t_prompt > 0 ? st.n_prompt / st.t_prompt : 0.0, st.n_gen,
                 st.t_gen > 0 ? st.n_gen / st.t_gen : 0.0, sty.reset);
}

// Plain completion of raw text (no chat template).
void run_raw(Session& s, const Tokenizer& tok, const Args& a, const std::string& text, const Style& sty) {
    std::vector<int32_t> ids;
    tok.encode_text(text, ids);
    if (ids.empty()) fatal("empty prompt");
    Stats st;
    s.sync(ids, st);
    SamplerParams sp = sampler_params(a, true);
    Sampler sampler(sp, s.model.cfg().n_vocab);
    Utf8Stream utf8;
    const int limit = a.max_tokens > 0 ? a.max_tokens : 512;
    const double t0 = now_sec();
    for (int i = 0; i < limit && g_interrupts.load() == 0; i++) {
        const int32_t id = sampler.sample(s.logits.data());
        sampler.accept(id);
        st.n_gen++;
        if (tok.is_control(id)) break;
        std::fputs(utf8.push(tok.token_bytes(id)).c_str(), stdout);
        std::fflush(stdout);
        s.feed(id);
    }
    std::fputs(utf8.flush().c_str(), stdout);
    std::fputs("\n", stdout);
    st.t_gen = now_sec() - t0;
    if (a.stats) print_stats(st, sty);
}

int run_bench(const Model& model, const Tokenizer& tok, ThreadPool& tp, const Args& a) {
    const char* text =
        "Write a detailed technical explanation of how a modern CPU executes a program, covering the "
        "fetch-decode-execute cycle, pipelining, branch prediction, out-of-order execution, caches and "
        "virtual memory. Use concrete examples and explain the trade-offs involved in each mechanism.";
    std::vector<ChatMessage> msgs = {{"user", text, "", {}, ""}};
    ChatOptions opt;
    opt.reasoning_effort = a.effort;
    std::vector<int32_t> prompt = encode_chat(tok, msgs, opt);

    std::fprintf(stderr, "reading weights into memory ...\n");
    double t0 = now_sec();
    model.prefault(tp);
    std::fprintf(stderr, "  %.1f GB in %.1fs\n", model.weight_bytes() / 1e9, now_sec() - t0);

    Session s(model, tp);
    s.ctx.set_fast(!a.exact);
    if (a.batch > 0) s.ctx.set_batch_size(uint32_t(a.batch));
    Stats st;
    // warm-up pass so page faults and frequency ramps do not pollute the numbers
    s.sync(prompt, st);
    for (int i = 0; i < 16; i++) {
        int32_t id = static_cast<int32_t>(std::max_element(s.logits.begin(), s.logits.end()) - s.logits.begin());
        s.feed(id);
    }
    s.clear();
    s.ctx.profile().reset();

    s.sync(prompt, st);
    Profile prefill = s.ctx.profile();
    s.ctx.profile().reset();
    t0 = now_sec();
    std::vector<int32_t> out;
    for (int i = 0; i < a.bench; i++) {
        // greedy, never stopping: end-of-turn tokens are skipped so the run has a fixed length
        int32_t best = -1;
        float bv = -INFINITY;
        const float* lg = s.logits.data();
        for (uint32_t v = 0; v < model.cfg().n_vocab; v++)
            if (lg[v] > bv && !tok.is_control(static_cast<int32_t>(v))) { bv = lg[v]; best = static_cast<int32_t>(v); }
        out.push_back(best);
        s.feed(best);
    }
    st.t_gen = now_sec() - t0;
    st.n_gen = out.size();
    std::printf("%s\n", tok.decode(out).c_str());
    std::fprintf(stderr, "\nthreads %d\n", tp.size());
    std::fprintf(stderr, "prefill : %zu tokens in %.3fs = %.2f tok/s\n", st.n_prompt, st.t_prompt, st.n_prompt / st.t_prompt);
    std::fprintf(stderr, "generate: %zu tokens in %.3fs = %.2f tok/s  (%.2f ms/token)\n", st.n_gen, st.t_gen,
                 st.n_gen / st.t_gen, 1e3 * st.t_gen / st.n_gen);
    if (a.profile) print_profile(s.ctx.profile());
    (void)prefill;
    return 0;
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) fatal("cannot read %s", path.c_str());
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

}  // namespace

int main(int argc, char** argv) {
    Args a;
    if (!parse_args(argc, argv, a)) return 2;
    if (a.model.empty()) a.model = find_default_model(argv[0]);
    if (a.model.empty()) {
        std::fprintf(stderr, "no model given and none found in ./models (use -m PATH; see --help)\n");
        return 2;
    }

    const bool tty_out = isatty(STDOUT_FILENO), tty_in = isatty(STDIN_FILENO);
    Style sty;
    if (tty_out && !a.no_color) sty = {"\033[2m", "\033[1m", "\033[0m"};
    Style err_sty;
    if (isatty(STDERR_FILENO) && !a.no_color) err_sty = {"\033[2m", "\033[1m", "\033[0m"};

    std::string err;
    double t0 = now_sec();
    auto model = Model::load({a.model}, &err);
    if (!model) { std::fprintf(stderr, "failed to load model: %s\n", err.c_str()); return 1; }
    auto tok = Tokenizer::from_gguf(model->meta_file(), &err);
    if (!tok) { std::fprintf(stderr, "failed to load tokenizer: %s\n", err.c_str()); return 1; }
    ThreadPool tp(a.threads);
    const ModelConfig& c = model->cfg();
    std::fprintf(stderr, "%sloaded %s in %.2fs: %u layers, %.1f GB weights, %d threads%s\n", err_sty.dim,
                 a.model.c_str(), now_sec() - t0, c.n_layer, model->weight_bytes() / 1e9, tp.size(), err_sty.reset);

    if (a.mlock) model->lock_memory();
    if (a.bench > 0) return run_bench(*model, *tok, tp, a);

    // Read the weights into the page cache in the background so the first tokens are not
    // slowed down by disk reads; generation can start at any time.
    std::thread warm;
    if (a.warm && !a.mlock) warm = std::thread([&] { model->prefault_background(); });
    struct Joiner {
        std::thread& t;
        ~Joiner() { if (t.joinable()) t.join(); }
    } joiner{warm};

    std::signal(SIGINT, on_sigint);
    Session session(*model, tp);
    session.ctx.set_fast(!a.exact);
    if (a.batch > 0) session.ctx.set_batch_size(uint32_t(a.batch));
    const bool thinking = a.effort != "off";
    ChatOptions opt;
    opt.reasoning_effort = a.effort;
    opt.preserve_thinking = !a.no_preserve_thinking;

    std::string one_shot = a.prompt;
    if (!a.prompt_file.empty()) one_shot += read_file(a.prompt_file);
    if (!one_shot.empty() || !tty_in) {
        if (one_shot.empty()) {
            std::stringstream ss;
            ss << std::cin.rdbuf();
            one_shot = ss.str();
        }
        if (a.raw) {
            run_raw(session, *tok, a, one_shot, err_sty);
        } else {
            std::vector<ChatMessage> msgs;
            if (!a.system.empty()) msgs.push_back({"system", a.system, "", {}, ""});
            msgs.push_back({"user", one_shot, "", {}, ""});
            Stats st;
            session.sync(encode_chat(*tok, msgs, opt), st);
            generate_chat(session, *tok, a, thinking, sty, st);
            if (a.stats) print_stats(st, err_sty);
        }
        if (a.profile) print_profile(session.ctx.profile());
        model->stop_background();
        return 0;
    }

    // interactive chat
    std::fprintf(stderr, "%sChat with Qwen4-35B-A3B. Commands: /reset  /effort xhigh|high|low|off  /exit   "
                         "(end a line with \\ to continue it; Ctrl-C stops a reply)%s\n",
                 err_sty.dim, err_sty.reset);
    std::vector<ChatMessage> msgs;
    if (!a.system.empty()) msgs.push_back({"system", a.system, "", {}, ""});
    const size_t n_base = msgs.size();
    Args cur = a;
    for (;;) {
        g_interrupts.store(0);
        std::fprintf(stderr, "\n%s>%s ", err_sty.bold, err_sty.reset);
        std::string input, line;
        bool eof = false;
        for (;;) {
            if (!std::getline(std::cin, line)) { eof = true; break; }
            if (!line.empty() && line.back() == '\\') {
                line.pop_back();
                input += line + "\n";
                std::fprintf(stderr, "%s.%s ", err_sty.bold, err_sty.reset);
                continue;
            }
            input += line;
            break;
        }
        if (eof && input.empty()) break;
        if (input.empty()) continue;
        if (input == "/exit" || input == "/quit") break;
        if (input == "/reset") {
            msgs.resize(n_base);
            session.clear();
            std::fprintf(stderr, "%s(conversation cleared)%s\n", err_sty.dim, err_sty.reset);
            continue;
        }
        if (input.rfind("/effort", 0) == 0) {
            std::string v = input.size() > 8 ? input.substr(8) : "";
            if (v == "xhigh" || v == "high" || v == "low" || v == "off") {
                cur.effort = v;
                std::fprintf(stderr, "%s(reasoning effort: %s)%s\n", err_sty.dim, v.c_str(), err_sty.reset);
            } else {
                std::fprintf(stderr, "usage: /effort xhigh|high|low|off\n");
            }
            continue;
        }
        if (input == "/help") {
            std::fprintf(stderr, "/reset  clear the conversation\n/effort LEVEL  change reasoning effort\n/exit  quit\n");
            continue;
        }
        msgs.push_back({"user", input, "", {}, ""});
        opt.reasoning_effort = cur.effort;
        Stats st;
        try {
            session.sync(encode_chat(*tok, msgs, opt), st);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "error: %s\n", e.what());
            msgs.pop_back();
            continue;
        }
        ChatMessage reply = generate_chat(session, *tok, cur, cur.effort != "off", sty, st);
        msgs.push_back(std::move(reply));
        if (a.stats) print_stats(st, err_sty);
        if (a.profile) { print_profile(session.ctx.profile()); session.ctx.profile().reset(); }
        if (eof) break;
    }
    model->stop_background();
    return 0;
}
