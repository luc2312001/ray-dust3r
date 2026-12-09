import sys

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

cxx_flags = ["/O2"] if sys.platform == "win32" else ["-O3"]

setup(
    name="curayrope",
    ext_modules=[
        CUDAExtension(
            name="curayrope",
            sources=["curayrope.cpp", "curayrope_kernel.cu"],
            extra_compile_args={"cxx": cxx_flags, "nvcc": ["-O3", "--use_fast_math"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
