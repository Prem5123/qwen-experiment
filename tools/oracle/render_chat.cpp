// render_chat: render a single-user-message chat prompt with the chat template embedded in a GGUF,
// using llama.cpp's own chat-template code (libllama-common, Jinja engine) with default options
// and add_generation_prompt = true. Development-only oracle helper, see README.md.
//
// usage: render_chat MODEL.gguf "user message" OUT.txt [TEMPLATE_OUT.jinja]

#include "llama.h"
#include "chat.h"

#include <cstdio>
#include <string>

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s MODEL.gguf \"user message\" OUT.txt [TEMPLATE_OUT.jinja]\n", argv[0]);
        return 1;
    }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;   // metadata + tokenizer only, no weights
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "failed to load %s\n", argv[1]); return 1; }

    if (argc >= 5) {
        const char * tmpl = llama_model_chat_template(model, nullptr);
        FILE * f = fopen(argv[4], "wb");
        if (!f || !tmpl) { fprintf(stderr, "cannot write template\n"); return 1; }
        fputs(tmpl, f);
        fclose(f);
    }

    common_chat_templates_ptr tmpls = common_chat_templates_init(model, "");
    common_chat_templates_inputs in;          // defaults: use_jinja, add_generation_prompt, enable_thinking
    common_chat_msg msg;
    msg.role    = "user";
    msg.content = argv[2];
    in.messages.push_back(msg);
    common_chat_params out = common_chat_templates_apply(tmpls.get(), in);
    const std::string prompt = out.prompt.str();

    FILE * f = fopen(argv[3], "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", argv[3]); return 1; }
    fwrite(prompt.data(), 1, prompt.size(), f);
    fclose(f);
    fprintf(stderr, "render_chat: format=%s add_generation_prompt=%d enable_thinking=%d, %zu bytes\n",
            common_chat_format_name(out.format), (int) in.add_generation_prompt, (int) in.enable_thinking, prompt.size());

    // for comparison: the non-Jinja built-in template matcher of the C API
    llama_chat_message cm = { "user", argv[2] };
    char buf[8192];
    const int n = llama_chat_apply_template(llama_model_chat_template(model, nullptr), &cm, 1, true, buf, sizeof(buf));
    if (n < 0) {
        fprintf(stderr, "render_chat: llama_chat_apply_template (C API, no Jinja) does not recognise this template (%d)\n", n);
    } else {
        fprintf(stderr, "render_chat: llama_chat_apply_template (C API, no Jinja) renders %d bytes, %s the Jinja result\n",
                n, std::string(buf, std::min(n, (int) sizeof(buf))) == prompt ? "identical to" : "DIFFERENT from");
    }

    llama_model_free(model);
    llama_backend_free();
    return 0;
}
