// Three tiny synthetic tensors. No checkpoint or inference is needed.
#include <ggml.h>
#include <gguf.h>
#include <string>

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    auto *memory = ggml_init({8192, nullptr, false});
    auto *file = gguf_init_empty();
    gguf_set_val_str(file, "general.architecture", "deepseek41");
    auto add = [&](const char *name, ggml_type type, int columns) {
        auto *t = ggml_new_tensor_1d(memory, type, columns);
        ggml_set_name(t, name);
        ggml_set_zero(t);
        gguf_add_tensor(file, t);
    };
    add("test.weight", GGML_TYPE_IQ1_S, 256);
    add("per_layer_token_embd.weight", GGML_TYPE_IQ4_NL, 32);
    add("output.weight", GGML_TYPE_BF16, 32);
    const std::string mode = argv[1];
    if (mode == "split") gguf_set_val_u16(file, "split.count", 2);
    const bool ok = gguf_write_to_file(file, argv[2], mode == "truncated");
    gguf_free(file);
    ggml_free(memory);
    return ok ? 0 : 1;
}
