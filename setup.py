# This setup.py refers to the open-source project: https://github.com/YuxueYang1204/CudaDemo

import os
from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


source_folder = './self_ops/src/'
project_path = os.path.dirname(os.path.abspath(__file__))

debug_mode = bool(int(os.getenv("DEBUG", "0")))
extra_link_args = []
extra_compile_args = {
    "cxx": [
        "-O3" if not debug_mode else "-O0"
    ],
    "nvcc": [
        "-O3" if not debug_mode else "-O0",
        "--ptxas-options=-v"
    ],
}
if debug_mode:
    extra_compile_args["cxx"] = ["-O0", "-g"]
    extra_compile_args["nvcc"] = [
        "-O0",
        "-G",           # enable device debugging
        "-g",           # host debug symbols
        "-lineinfo",    # map SASS back to .cu line numbers
        "--ptxas-options=-v",
    ]
    extra_link_args = ["-O0", "-g"]


setup(
    name='approx_ops',
    packages=find_packages(),
    version='0.1.0',
    author='Chang Meng',
    ext_modules=[
        CUDAExtension(
            'approx_ops',
            [f'{source_folder}/op_register.cpp',
             f'{source_folder}/approx_unsigned_gemm_forward.cu',
             f'{source_folder}/approx_signed_gemm_forward.cu',
             f'{source_folder}/approx_unsigned_gemm_backward_grad2d.cu',
             f'{source_folder}/approx_unsigned_gemm_backward_grad1d.cu',
             f'{source_folder}/approx_signed_gemm_backward_grad1d.cu',
             ],
            extra_compile_args=extra_compile_args,
            extra_link_args=extra_link_args,
        ),
    ],
    cmdclass={
        'build_ext': BuildExtension.with_options(use_ninja=True, parallel=32)
    }
)