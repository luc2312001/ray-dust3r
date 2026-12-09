#include <torch/extension.h>

torch::Tensor ray_angles_cuda(torch::Tensor rays);

torch::Tensor ray_angles(torch::Tensor rays) {
    TORCH_CHECK(rays.is_cuda(), "rays must be a CUDA tensor");
    TORCH_CHECK(rays.is_contiguous(), "rays must be contiguous");
    TORCH_CHECK(rays.scalar_type() == at::kFloat, "rays must use float32");
    TORCH_CHECK(rays.dim() == 3 && rays.size(2) == 3,
                "rays must have shape (batch, tokens, 3)");
    return ray_angles_cuda(rays);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("ray_angles", &ray_angles, "Convert camera rays to G-Ray angles");
}
