#include <cuda_runtime.h>
#include <torch/extension.h>
#include <torch/serialize/tensor.h>


void approx_unsigned_gemm_forward_gpu(const at::Tensor &a_tensor, const at::Tensor &b_tensor, at::Tensor &c_tensor, const at::Tensor &lut_appmult_tensor, const int bit_num);
void approx_int8_gemm_forward_gpu(const at::Tensor &a_tensor, const at::Tensor &b_tensor, at::Tensor &c_tensor, const at::Tensor &lut_appmult_tensor);
void approx_unsigned_gemm_backward_grad2d_gpu(const at::Tensor &gc_tensor, const at::Tensor &a_tensor, const at::Tensor &b_tensor, at::Tensor &ga_tensor, at::Tensor &gb_tensor, const at::Tensor &lut_grad_a_tensor, const at::Tensor &lut_grad_b_tensor, const int bit_num);
void approx_unsigned_gemm_backward_grad1d_gpu(const at::Tensor &gc_tensor, const at::Tensor &a_tensor, const at::Tensor &b_tensor, at::Tensor &ga_tensor, at::Tensor &gb_tensor, const at::Tensor &lut_grad_a_tensor, const at::Tensor &lut_grad_b_tensor, const int quantization_bit);
void approx_int8_gemm_backward_grad1d_gpu(const at::Tensor &gc_tensor, const at::Tensor &a_tensor, const at::Tensor &b_tensor, at::Tensor &ga_tensor, at::Tensor &gb_tensor, const at::Tensor &lut_grad_a_tensor, const at::Tensor &lut_grad_b_tensor);


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("approx_unsigned_gemm_forward", &approx_unsigned_gemm_forward_gpu, "approximate unsigned <=8-bit gemm forward (CUDA)");
    m.def("approx_int8_gemm_forward", &approx_int8_gemm_forward_gpu, "approximate gemm forward with signed 8-bit (CUDA)");
    m.def("approx_unsigned_gemm_backward_grad2d", &approx_unsigned_gemm_backward_grad2d_gpu, "backward pass for unsigned <=8 bit gemm with 2D-LUT gradient (CUDA)");
    m.def("approx_unsigned_gemm_backward_grad1d", &approx_unsigned_gemm_backward_grad1d_gpu, "backward pass for unsigned <=8 bit gemm with 1D-LUT gradient (CUDA)");
    m.def("approx_int8_gemm_backward_grad1d", &approx_int8_gemm_backward_grad1d_gpu, "backward pass for signed 8 bit gemm with 1D-LUT gradient (CUDA)");
}
