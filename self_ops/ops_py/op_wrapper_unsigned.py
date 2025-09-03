import torch
import numpy as np
import torch.nn.functional as F
from torch.autograd import Function

import approx_ops
from apptrain.glob_vars import GLOB_VAR


class ApproxUnsignedGemm_STE(Function):
    """Approximate GEMM with Straight-Through Estimator (STE) gradient."""
    @staticmethod
    def forward(ctx, a, b):
        """gemm function forward.
        Args:
            a (torch.Tensor): [M, K]
            b (torch.Tensor): [K, N]
        
        Returns:
            c (torch.Tensor): [M, N]
        """
        # save for backward
        ctx.save_for_backward(a, b)
        # check input dtype
        a, b = a.to(torch.uint8), b.to(torch.uint8)
        # prepare input & output tensors 
        a_cont, b_cont = a.contiguous(), b.contiguous()
        M, K, N = a.shape[0], a.shape[1], b.shape[1]
        c = a.new_zeros(M, N).to(torch.uint32)
        # call gemm forward function
        approx_ops.approx_unsigned_gemm_forward(a_cont, b_cont, c, GLOB_VAR.APP_MULT_LUTS.lut_appmult, GLOB_VAR.APP_MULT_LUTS.quantization_bit)
        # convert output dtype 
        c = c.to(torch.float32)
        return c

    @staticmethod
    def backward(ctx, g_c):
        """gemm function backward.
        Args:
            g_c (torch.Tensor): [M, N], float32
        
        Returns:
            g_a (torch.Tensor): [M, K], float32
            g_b (torch.Tensor): [K, N], float32
        """
        # check input dtype
        assert g_c.dtype == torch.float32
        # get saved tensors
        a, b, = ctx.saved_tensors
        at = a.t().contiguous().to(torch.float32)
        bt = b.t().contiguous().to(torch.float32)
        # call straight-through estimator
        g_a = torch.matmul(g_c.contiguous(), bt)
        g_b = torch.matmul(at, g_c.contiguous())
        return g_a, g_b

approx_unsigned_gemm_ste = ApproxUnsignedGemm_STE.apply


class ApproxUnsignedGemm_Grad2d(Function):
    """Approximate GEMM with difference-based gradient."""
    @staticmethod
    def forward(ctx, a, b):
        """gemm function forward.
        Args:
            a (torch.Tensor): [M, K]
            b (torch.Tensor): [K, N]
        
        Returns:
            c (torch.Tensor): [M, N]
        """
        # check input dtype
        a, b = a.to(torch.uint8), b.to(torch.uint8)
        # prepare input & output tensors 
        a_cont, b_cont = a.contiguous(), b.contiguous()
        M, K, N = a.shape[0], a.shape[1], b.shape[1]
        c = a.new_zeros(M, N).to(torch.uint32)
        # call gemm forward function
        approx_ops.approx_unsigned_gemm_forward(a_cont, b_cont, c, GLOB_VAR.APP_MULT_LUTS.lut_appmult, GLOB_VAR.APP_MULT_LUTS.quantization_bit)
        # convert output dtype 
        c = c.to(torch.float32)
        # save for backward
        ctx.save_for_backward(a_cont, b_cont)
        ctx.ori_shape = (M, K, N)
        return c

    @staticmethod
    def backward(ctx, g_c):
        """gemm function backward.
        Args:
            g_c (torch.Tensor): [M, N], float32
        
        Returns:
            g_a (torch.Tensor): [M, K], float32
            g_b (torch.Tensor): [K, N], float32
        """
        # check input dtype
        assert g_c.dtype == torch.float32
        # get saved tensors
        a_cont, b_cont, = ctx.saved_tensors
        M, K, N = ctx.ori_shape
        # prepare output tensors
        g_a, g_b = g_c.new_zeros(M, K), g_c.new_zeros(K, N)
        # call gemm backward function
        approx_ops.approx_unsigned_gemm_backward_grad2d(g_c.contiguous(), a_cont, b_cont, g_a, g_b, GLOB_VAR.APP_MULT_LUTS.lut_grad_a, GLOB_VAR.APP_MULT_LUTS.lut_grad_b, GLOB_VAR.APP_MULT_LUTS.quantization_bit)
        # approx_ops.approx_gemm_backward_grad8b(g_c.contiguous(), a_cont, b_cont, g_a, g_b, lut_grad_a, lut_grad_b)
        # approx_ops.approx_gemm_backward_nolut(g_c.contiguous(), a_cont, b_cont, g_a, g_b)
        return g_a * GLOB_VAR.APP_MULT_LUTS.grad_scale_factor, g_b * GLOB_VAR.APP_MULT_LUTS.grad_scale_factor

approx_unsigned_gemm_grad2d = ApproxUnsignedGemm_Grad2d.apply


class ApproxUnsignedGemm_Grad1d(Function):
    """Approximate GEMM with difference-based gradient."""
    @staticmethod
    def forward(ctx, a, b):
        """gemm function forward.
        Args:
            a (torch.Tensor): [M, K]
            b (torch.Tensor): [K, N]
        
        Returns:
            c (torch.Tensor): [M, N]
        """
        # check input dtype
        a, b = a.to(torch.uint8), b.to(torch.uint8)
        # prepare input & output tensors 
        a_cont, b_cont = a.contiguous(), b.contiguous()
        M, K, N = a.shape[0], a.shape[1], b.shape[1]
        c = a.new_zeros(M, N).to(torch.uint32)
        # call gemm forward function
        approx_ops.approx_unsigned_gemm_forward(a_cont, b_cont, c, GLOB_VAR.APP_MULT_LUTS.lut_appmult, GLOB_VAR.APP_MULT_LUTS.quantization_bit)
        # convert output dtype 
        c = c.to(torch.float32)
        # save for backward
        ctx.save_for_backward(a_cont, b_cont)
        ctx.ori_shape = (M, K, N)
        return c

    @staticmethod
    def backward(ctx, g_c):
        """gemm function backward.
        Args:
            g_c (torch.Tensor): [M, N], float32
        
        Returns:
            g_a (torch.Tensor): [M, K], float32
            g_b (torch.Tensor): [K, N], float32
        """
        # check input dtype
        assert g_c.dtype == torch.float32
        # get saved tensors
        a_cont, b_cont, = ctx.saved_tensors
        M, K, N = ctx.ori_shape
        # prepare output tensors
        g_a, g_b = g_c.new_zeros(M, K), g_c.new_zeros(K, N)
        # call gemm backward function
        approx_ops.approx_unsigned_gemm_backward_grad1d(g_c.contiguous(), a_cont, b_cont, g_a, g_b, GLOB_VAR.APP_MULT_LUTS.lut_grad_a, GLOB_VAR.APP_MULT_LUTS.lut_grad_b, GLOB_VAR.APP_MULT_LUTS.quantization_bit)
        return g_a * GLOB_VAR.APP_MULT_LUTS.grad_scale_factor, g_b * GLOB_VAR.APP_MULT_LUTS.grad_scale_factor

approx_unsigned_gemm_grad1d = ApproxUnsignedGemm_Grad1d.apply


# class ApproxGemmConstScaleGrad(Function):
#     """Approximate GEMM with Straight-Through Estimator (STE) gradient."""
#     @staticmethod
#     def forward(ctx, a, b):
#         """gemm function forward.
#         Args:
#             a (torch.Tensor): [M, K]
#             b (torch.Tensor): [K, N]
        
#         Returns:
#             c (torch.Tensor): [M, N]
#         """
#         # save for backward
#         ctx.save_for_backward(a, b)
#         # check input dtype
#         a, b = a.to(torch.uint8), b.to(torch.uint8)
#         # prepare input & output tensors 
#         a_cont, b_cont = a.contiguous(), b.contiguous()
#         M, K, N = a.shape[0], a.shape[1], b.shape[1]
#         c = a.new_zeros(M, N).to(torch.uint32)
#         # call gemm forward function
#         approx_ops.approx_gemm_forward(a_cont, b_cont, c, GLOB_VAR.APP_MULT_LUTS.lut_appmult)
#         # convert output dtype 
#         c = c.to(torch.float32)
#         return c

#     @staticmethod
#     def backward(ctx, g_c):
#         """gemm function backward.
#         Args:
#             g_c (torch.Tensor): [M, N], float32
        
#         Returns:
#             g_a (torch.Tensor): [M, K], float32
#             g_b (torch.Tensor): [K, N], float32
#         """
#         # check input dtype
#         assert g_c.dtype == torch.float32
#         # get saved tensors
#         a, b, = ctx.saved_tensors
#         # call straight-through estimator
#         g_a = torch.matmul(g_c.contiguous(), b.t().contiguous()) * GLOB_VAR.APP_MULT_LUTS.const_grad_scale_inv
#         g_b = torch.matmul(a.t().contiguous(), g_c.contiguous()) * GLOB_VAR.APP_MULT_LUTS.const_grad_scale_inv
#         # return g_a / 1.0329352904751181, g_b / 1.0329352904751181
#         return g_a, g_b

# approx_gemm_const_scale_grad_op = ApproxGemmConstScaleGrad.apply


def approx_unsigned_linear_op(input, weight, bias, grad_choice):
    """approximate linear forward.
    Args:
        input (torch.Tensor): [batch_size, in_features]
        weight (torch.Tensor): [out_features, in_features]
        bias (torch.Tensor): [out_features]
    
    Returns:
        output (torch.Tensor): [batch_size, out_features]
    """
    assert bias is None, 'bias is not supported in approximate linear'

    if input.dim() > 2:
        # Workaround for 3 dimensional input using typical matrix mult
        # Reshape input to a 2D tensor with shape (batch_size * ..., in_features)
        input_2d = input.reshape(-1, input.size(-1))
        # Compute output using matrix multiplication
        if grad_choice == 'ste':
            output = approx_unsigned_gemm_ste(input_2d.reshape(-1, input.size(-1)), weight.t())
        elif grad_choice == 'grad1d':
            output = approx_unsigned_gemm_grad1d(input_2d.reshape(-1, input.size(-1)), weight.t())
        else:
            raise ValueError(f'Unknown grad_choice: {grad_choice}')
        # Reshape output to original shape of input tensor
        output_shape = input.size()[:-1] + (weight.size(0),)
        output = output.reshape(output_shape)
    else:
        if grad_choice == 'ste':
            output = approx_unsigned_gemm_ste(input, weight.t())
        elif grad_choice == 'grad1d':
            output = approx_unsigned_gemm_grad1d(input, weight.t())
        else:
            raise ValueError(f'Unknown grad_choice: {grad_choice}')
    return output


def approx_unsigned_conv2d_op(input, weight, bias, stride, padding, dilation, groups, grad_choice):
    """conv2d function forward.
    Args:
        input (torch.Tensor): [batch_size, in_channels, in_height, in_width]
        weight (torch.Tensor): [out_channels, in_channels, kernel_height, kernel_width]
        bias (torch.Tensor): [out_channels]
        stride (int)
        padding (int)
        dilation (int)
        groups (int)
        
    Returns:
        output (torch.Tensor): [batch_size, out_channels, out_height, out_width]
    """
    # check
    assert bias is None, 'bias is not supported in approximate convolution'
    assert groups == 1, 'groups is not supported in approximate convolution'
    stride, padding, dilation = stride[0], padding[0], dilation[0]

    # prepare input & output tensors
    batch_size, in_channels, in_height, in_width = input.shape
    out_channels, _, kernel_height, kernel_width = weight.shape
    out_height = (in_height + 2 * padding - dilation * (kernel_height - 1) - 1) // stride + 1
    out_width = (in_width + 2 * padding - dilation * (kernel_width - 1) - 1) // stride + 1

    # pad the input (zero padding)
    input_padded = F.pad(input, (padding, padding, padding, padding), mode='constant', value=0)        

    # Use unfold to create sliding windows
    input_unfolded = F.unfold(input_padded, kernel_size=(kernel_height, kernel_width), dilation=(dilation, dilation), stride=(stride, stride))

    # Reshape for matrix multiplication
    input_unfolded = input_unfolded.transpose(1, 2)  # Shape: (batch_size, num_windows, in_channels * kernel_height * kernel_width)
    input_unfolded = input_unfolded.reshape(-1, in_channels * kernel_height * kernel_width)  # Shape: (batch_size * num_windows, in_channels * kernel_height * kernel_width)
    weight_reshaped = weight.view(out_channels, -1).t()  # Shape: (in_channels * kernel_height * kernel_width, out_channels)

    # Perform the matrix multiplication
    if grad_choice == 'ste':
        output = approx_unsigned_gemm_ste(input_unfolded, weight_reshaped) # Shape: (batch_size * num_windows, out_channels)
    elif grad_choice == 'grad2d':
        output = approx_unsigned_gemm_grad2d(input_unfolded, weight_reshaped)
    elif grad_choice == 'grad1d':
        output = approx_unsigned_gemm_grad1d(input_unfolded, weight_reshaped)
    # elif grad_choice == 'const_scale':
    #     output = approx_gemm_const_scale_grad_op(input_unfolded, weight_reshaped)
    else:
        raise ValueError(f'Unknown grad_choice: {grad_choice}')

    # Reshape the output to (batch_size, out_channels, out_height, out_width)
    output = output.view(batch_size, out_height * out_width, out_channels).transpose(1, 2)  # Shape: (batch_size, out_channels, num_windows)
    output = output.view(batch_size, out_channels, out_height, out_width)  # Shape: (batch_size, out_channels, out_height, out_width)

    return output

