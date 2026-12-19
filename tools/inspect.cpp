// Read tensor descriptors only. The weight payload stays on disk.
#include <ggml.h>
#include <gguf.h>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>

using count = std::uint64_t;

struct Stats {
    count tensors = 0, values = 0, bytes = 0;
    void add(count n, count size) {
        if (values > UINT64_MAX - n || bytes > UINT64_MAX - size)
            throw std::runtime_error("tensor totals overflow");
        ++tensors;
        values += n;
        bytes += size;
    }
};

static void inspect(const char *path, bool candidate) {
    const count file_size = std::filesystem::file_size(path);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> owner(
        gguf_init_from_file(path, {true, nullptr}), gguf_free);
    const auto *g = owner.get();
    if (!g || gguf_get_n_tensors(g) < 1)
        throw std::runtime_error("expected a GGUF model with tensors");
    if (gguf_find_key(g, "split.count") >= 0)
        throw std::runtime_error("use a single unsplit GGUF for whole-file measurements");

    const auto arch = gguf_find_key(g, "general.architecture");
    const bool is_41 = arch >= 0 && gguf_get_kv_type(g, arch) == GGUF_TYPE_STRING &&
                       std::string(gguf_get_val_str(g, arch)) == "deepseek41";
    const count start = gguf_get_data_offset(g);
    if (start > file_size) throw std::runtime_error("truncated GGUF header");

    std::map<ggml_type, Stats> formats;
    Stats total;
    count table_bytes = 0;
    bool expected_table = false, output = false;
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
        const auto type = gguf_get_tensor_type(g, i);
        const auto *shape = gguf_get_tensor_ne(g, i);
        const count bytes = gguf_get_tensor_size(g, i);
        const count offset = gguf_get_tensor_offset(g, i);
        if (offset > file_size - start || bytes > file_size - start - offset)
            throw std::runtime_error("truncated tensor payload");
        count n = 1;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            if (shape[d] <= 0 || n > UINT64_MAX / shape[d])
                throw std::runtime_error("invalid tensor dimensions");
            n *= shape[d];
        }
        formats[type].add(n, bytes);
        total.add(n, bytes);
        const std::string name = gguf_get_tensor_name(g, i);
        if (name == "per_layer_token_embd.weight") {
            table_bytes = bytes;
            expected_table = type == GGML_TYPE_IQ4_NL && shape[0] == 256 &&
                             shape[1] == 768022850 && n == 196613849600ULL;
        }
        if (name == "output.weight") output = type == GGML_TYPE_BF16 || type == GGML_TYPE_F32;
    }
    const auto iq1 = formats.find(GGML_TYPE_IQ1_S);
    const count iq1_values = iq1 == formats.end() ? 0 : iq1->second.values;
    std::cout << "format\ttensors\tvalues\tbytes\n";
    for (const auto &[type, s] : formats)
        std::cout << ggml_type_name(type) << '\t' << s.tensors << '\t' << s.values << '\t' << s.bytes << '\n';
    std::cout << "total\t" << total.tensors << '\t' << total.values << '\t' << total.bytes << '\n'
              << "file_bytes=" << file_size << '\n'
              << "engram_bytes=" << table_bytes << '\n'
              << "other_tensor_bytes=" << total.bytes - table_bytes << '\n'
              << std::fixed << std::setprecision(5)
              << "file_bits_per_value=" << 8.0 * file_size / total.values << '\n'
              << "iq1_s_value_percent=" << 100.0 * iq1_values / total.values << '\n';
    if (candidate) {
        if (!is_41) throw std::runtime_error("expected deepseek41 architecture");
        if (!iq1_values)
            throw std::runtime_error("no IQ1_S tensors");
        if (!expected_table) throw std::runtime_error("expected the 1214 IQ4_NL Engram table");
        if (!output) throw std::runtime_error("expected BF16 or F32 output.weight");
    }
}

int main(int argc, char **argv) {
    const bool candidate = argc == 3 && std::string(argv[1]) == "--candidate";
    if (!candidate && argc != 2) {
        std::cerr << "usage: pmf-inspect [--candidate] model.gguf\n";
        return 2;
    }
    try {
        inspect(argv[argc-1], candidate);
    } catch (const std::exception &e) {
        std::cerr << "pmf-inspect: " << e.what() << '\n';
        return 1;
    }
}
