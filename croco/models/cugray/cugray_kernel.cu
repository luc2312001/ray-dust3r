#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void ray_angles_kernel(const float* rays, float* angles, int64_t count) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }

    const float x = rays[index * 3];
    const float y = rays[index * 3 + 1];
    const float z = rays[index * 3 + 2];
    angles[index * 2] = atan2f(x, z);
    angles[index * 2 + 1] = atan2f(y, z);
}

torch::Tensor ray_angles_cuda(torch::Tensor rays) {
    const auto count = rays.size(0) * rays.size(1);
    auto angles = torch::empty({rays.size(0), rays.size(1), 2}, rays.options());
    constexpr int threads = 256;
    const int blocks = static_cast<int>((count + threads - 1) / threads);
    ray_angles_kernel<<<blocks, threads>>>(
        rays.data_ptr<float>(), angles.data_ptr<float>(), count);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return angles;
}
