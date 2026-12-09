#include <torch/extension.h>

torch::Tensor apply_rope_cuda(
    torch::Tensor tokens,
    torch::Tensor cosine,
    torch::Tensor sine,
    bool inverse,
    bool split_half);

torch::Tensor apply_rope(
    torch::Tensor tokens,
    torch::Tensor cosine,
    torch::Tensor sine,
    bool inverse,
    bool split_half) {
    TORCH_CHECK(tokens.is_cuda() && cosine.is_cuda() && sine.is_cuda(),
                "tokens and rotary coefficients must be CUDA tensors");
    TORCH_CHECK(tokens.device() == cosine.device() && tokens.device() == sine.device(),
                "tokens and rotary coefficients must be on the same CUDA device");
    TORCH_CHECK(tokens.is_contiguous() && cosine.is_contiguous() && sine.is_contiguous(),
                "tokens and rotary coefficients must be contiguous");
    TORCH_CHECK(tokens.dim() == 4, "tokens must have shape (batch, heads, tokens, dim)");
    TORCH_CHECK(cosine.dim() == 4 && sine.sizes() == cosine.sizes(),
                "cosine and sine must have matching (batch, tokens, coords, freqs) shapes");
    TORCH_CHECK(tokens.size(0) == cosine.size(0) && tokens.size(2) == cosine.size(1),
                "rotary coefficients must match token batch and sequence dimensions");
    TORCH_CHECK(tokens.scalar_type() == cosine.scalar_type()
                && tokens.scalar_type() == sine.scalar_type(),
                "tokens and coefficients must have the same dtype");
    return apply_rope_cuda(tokens, cosine, sine, inverse, split_half);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("apply_rope", &apply_rope, "Apply rotary coefficients");
}
