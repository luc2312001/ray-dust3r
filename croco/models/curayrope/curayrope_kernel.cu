#include <torch/extension.h>
#include <ATen/Dispatch.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

template <typename scalar_t>
__global__ void apply_rope_kernel(
    const scalar_t* tokens,
    const scalar_t* cosine,
    const scalar_t* sine,
    scalar_t* output,
    int64_t count,
    int heads,
    int length,
    int head_dim,
    int coord_dim,
    int num_freqs,
    bool inverse,
    bool split_half) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }

    const int channel = index % head_dim;
    const int token_index = static_cast<int>((index / head_dim) % length);
    const int batch_index = static_cast<int>(index / (static_cast<int64_t>(head_dim) * length * heads));
    const int rope_dim = 2 * coord_dim * num_freqs;
    if (channel >= rope_dim) {
        output[index] = tokens[index];
        return;
    }

    int pair_index;
    int coordinate;
    int frequency;
    int64_t pair_start;
    if (split_half) {
        const int half = coord_dim * num_freqs;
        pair_index = channel % half;
        frequency = pair_index / coord_dim;
        coordinate = pair_index % coord_dim;
        pair_start = index - channel + pair_index;
    } else {
        const int pair = channel / 2;
        coordinate = pair / num_freqs;
        frequency = pair % num_freqs;
        pair_start = index - channel + pair * 2;
    }
    const int64_t coeff_index = split_half
        ? ((static_cast<int64_t>(batch_index) * length + token_index) * num_freqs + frequency)
          * coord_dim + coordinate
        : ((static_cast<int64_t>(batch_index) * length + token_index) * coord_dim + coordinate)
          * num_freqs + frequency;
    const float x = static_cast<float>(tokens[pair_start]);
    const float y = static_cast<float>(tokens[pair_start + (split_half ? coord_dim * num_freqs : 1)]);
    const float c = static_cast<float>(cosine[coeff_index]);
    const float s = static_cast<float>(sine[coeff_index]) * (inverse ? -1.0f : 1.0f);
    const bool first_half = split_half ? channel < coord_dim * num_freqs : channel % 2 == 0;
    output[index] = static_cast<scalar_t>(first_half ? x * c - y * s : x * s + y * c);
}

torch::Tensor apply_rope_cuda(
    torch::Tensor tokens,
    torch::Tensor cosine,
    torch::Tensor sine,
    bool inverse,
    bool split_half) {
    const int64_t heads = tokens.size(1);
    const int64_t length = tokens.size(2);
    const int64_t head_dim = tokens.size(3);
    const int64_t coord_dim = split_half ? cosine.size(3) : cosine.size(2);
    const int64_t num_freqs = split_half ? cosine.size(2) : cosine.size(3);
    TORCH_CHECK(coord_dim > 0 && num_freqs > 0, "rotary coefficient dimensions must be nonempty");
    TORCH_CHECK(2 * coord_dim * num_freqs <= head_dim,
                "rotary coefficients exceed the attention head dimension");

    auto output = torch::empty_like(tokens);
    const int64_t count = tokens.numel();
    constexpr int threads = 256;
    const int blocks = static_cast<int>((count + threads - 1) / threads);
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::kHalf, at::kBFloat16, tokens.scalar_type(), "apply_rayrope_cuda", [&] {
            apply_rope_kernel<scalar_t><<<blocks, threads>>>(
                tokens.data_ptr<scalar_t>(), cosine.data_ptr<scalar_t>(), sine.data_ptr<scalar_t>(),
                output.data_ptr<scalar_t>(), count, static_cast<int>(heads),
                static_cast<int>(length), static_cast<int>(head_dim),
                static_cast<int>(coord_dim), static_cast<int>(num_freqs), inverse, split_half);
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
