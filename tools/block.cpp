// Exercise the pinned IQ1_S kernel with a deterministic signal and uniform importance.
// This measures encoding size and reconstruction on one block, never model accuracy.
#include <ggml.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    constexpr int width = 256;
    constexpr auto type = GGML_TYPE_IQ1_S;
    std::array<float, width> input{}, importance{}, decoded{};
    for (int i = 0; i < width; ++i) {
        input[i] = static_cast<float>((i * 37) % 257 - 128) / 128.0f;
        importance[i] = 1.0f;
    }
    std::vector<std::uint8_t> packed(ggml_row_size(type, width));
    const auto bytes = ggml_quantize_chunk(type, input.data(), packed.data(),
                                          0, 1, width, importance.data());
    if (bytes != 50 || bytes != packed.size()) return 1;
    ggml_get_type_traits(type)->to_float(packed.data(), decoded.data(), width);
    double square_error = 0, energy = 0;
    for (int i = 0; i < width; ++i) {
        const double delta = input[i] - decoded[i];
        square_error += delta * delta;
        energy += input[i] * input[i];
    }
    ggml_quantize_free();
    std::cout << "values=" << width << "\niq1_s_bytes=" << bytes
              << "\nbits_per_value=" << 8.0 * bytes / width
              << "\nrmse=" << std::sqrt(square_error / width) << '\n';
    return std::isfinite(square_error) && square_error < energy ? 0 : 1;
}
