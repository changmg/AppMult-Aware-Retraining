import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Union
from torch.autograd import Function

import self_ops

from apptrain.quantizer import UniformAffineQuantizer
from self_ops import AppMultLookupTables
from apptrain.glob_vars import GLOB_VAR
print_log = GLOB_VAR.LOGGER.info


class ApproxLayer(nn.Module):
    """
    Quantized layer that can perform quantized convolution/linear or normal convolution/linear operation.
    """
    def __init__(self, org_module: Union[nn.Conv2d, nn.Linear], name: str, weight_quant_params: dict, act_quant_params: dict, grad_choice: str):
        """
        Initialize the ApproxLayer with a given module and quantization parameters.
        :param org_module: The original module to be quantized, should be a subclass of nn.Conv2d or nn.Linear.
        :param weight_quant_params: Dictionary containing quantization parameters for weights, keyed by 'n_bits' and 'channel_wise'.
        :param act_quant_params: Dictionary containing quantization parameters for activations, keyed by 'n_bits' and 'channel_wise' (channel_wise should be always False for activations).
        :param grad_choice: The gradient choice for quant, can be 'ste' (straight-through estimator) or 'diff' (difference-based gradient).
        """
        super(ApproxLayer, self).__init__()
        # check
        assert weight_quant_params['n_bits'] <= 8 and act_quant_params['n_bits'] <= 8, 'Only support <=8-bit quantization'
        self.use_symmetric = weight_quant_params['use_symmetric']
        assert self.use_symmetric == act_quant_params['use_symmetric'], 'Weight and activation quantization should have the same symmetric setting'
        if self.use_symmetric:
            assert weight_quant_params['n_bits'] == 8 and act_quant_params['n_bits'] == 8, 'Only support symmetric quantization for 8-bit'
        # save original module parameters
        if isinstance(org_module, nn.Conv2d):
            self.fwd_kwargs = dict(stride=org_module.stride, padding=org_module.padding, dilation=org_module.dilation, groups=org_module.groups)
            self.fwd_func = F.conv2d
            assert org_module.groups == 1
            self.app_fwd_func = self_ops.approx_int8_conv2d_op if self.use_symmetric else self_ops.approx_unsigned_conv2d_op
            self.bias_view_shape = (1, org_module.out_channels, 1, 1)
            self._extra_repr = org_module.extra_repr() + f'\n{name} function: conv2d'
            self.kernel_size = org_module.kernel_size
            self.stride = org_module.stride
            self.padding = org_module.padding
            self.dilation = org_module.dilation
            self.out_channels = org_module.out_channels
        elif isinstance(org_module, nn.Linear):
            self.fwd_kwargs = dict()
            self.fwd_func = F.linear
            self.app_fwd_func = self_ops.approx_int8_linear_op if self.use_symmetric else self_ops.approx_unsigned_linear_op
            self.bias_view_shape = (1, org_module.out_features)
            self._extra_repr = org_module.extra_repr() + f'\n{name} function: linear'
            self.in_features = org_module.in_features
            self.out_features = org_module.out_features
        else:
            raise ValueError('Unknown module type: {}'.format(type(org_module)))
        self.weight = org_module.weight
        self.bias = org_module.bias
        self.name = name
        # status parameters
        self.register_buffer('use_weight_quant', torch.tensor(False, dtype=torch.bool))
        self.register_buffer('use_act_quant', torch.tensor(False, dtype=torch.bool))
        self.register_buffer('use_appmult', torch.tensor(False, dtype=torch.bool))
        self.cali_appmult = False
        self.layer_id = -1
        # initialize quantizer
        self.scale_view_shape = self.bias_view_shape if weight_quant_params['channel_wise'] else (1,)
        if isinstance(org_module, nn.Conv2d):
            weight_quantizer_shape = (self.weight.shape[0], 1, 1, 1) if weight_quant_params['channel_wise'] else ()
        elif isinstance(org_module, nn.Linear):
            weight_quantizer_shape = (self.weight.shape[0], 1) if weight_quant_params['channel_wise'] else ()
        else:
            raise ValueError('Unknown module type: {}'.format(type(org_module)))
        assert not act_quant_params['channel_wise']
        act_quantizer_shape = ()
        self.weight_quantizer = UniformAffineQuantizer(**weight_quant_params, quantizer_shape=weight_quantizer_shape, observer='minmax')
        self.act_quantizer = UniformAffineQuantizer(**act_quant_params, quantizer_shape=act_quantizer_shape, observer='minmax')
        # initialize number of MACs
        self.num_macs = None # will be calculated later
        self.hook_registered = False
        # initialize gradient choice
        self.grad_choice = grad_choice

    def compute_num_macs(self):
        """
        Compute the number of MACs for the layer.
        """
        def hook_fn(module, input, output):
            x = input[0]
            if self.fwd_func is F.conv2d:
                # x shape: (N, C_in, H_in, W_in)
                N, C_in, H_in, W_in = x.shape
                K_h, K_w = self.kernel_size
                S_h, S_w = self.stride
                P_h, P_w = self.padding
                D_h, D_w = self.dilation
                H_out = (H_in + 2 * P_h - D_h * (K_h - 1) - 1) // S_h + 1
                W_out = (W_in + 2 * P_w - D_w * (K_w - 1) - 1) // S_w + 1
                self.num_macs = C_in * K_h * K_w * self.out_channels * H_out * W_out
                print_log(f'layer_id = {self.layer_id}, H_in = {H_in}, W_in = {W_in}, C_in = {C_in}, K_h = {K_h}, K_w = {K_w}, C_out = {self.out_channels}, H_out = {H_out}, W_out = {W_out}, #MACs = {self.num_macs}')
            elif self.fwd_func is F.linear:
                # x shape: (N, in_features)
                self.num_macs = self.in_features * self.out_features
                print_log(f'layer_id = {self.layer_id}, in_features = {self.in_features}, out_features = {self.out_features}, #MACs = {self.num_macs}')
            else:
                raise ValueError('Unknown function: {}'.format(self.fwd_func))
            # Unregister the hook after first use
            self._macs_hook.remove()
        if not self.hook_registered:
            self._macs_hook = self.register_forward_hook(hook_fn)
            self.hook_registered = True

    def forward(self, input: torch.Tensor):
        """
        Forward pass of the ApproxLayer.
        :param input: Input tensor to the layer.
        :return: Output tensor after applying the quantized and approximate multiplication operations.
        """
        if not self.use_appmult:
            input_fq = self.act_quantizer(input) if self.use_act_quant else input
            weight_fq = self.weight_quantizer(self.weight) if self.use_weight_quant else self.weight
            out = self.fwd_func(input_fq, weight_fq, bias=self.bias, **self.fwd_kwargs)
        else:
            assert self.use_act_quant and self.use_weight_quant, 'AppMult requires both weight and activation quantization'
            with torch.cuda.amp.autocast(dtype=torch.float32): 
                input_int = self.act_quantizer.forward_fast(input)
                weight_int = self.weight_quantizer.forward_fast(self.weight)
                scale_a, zero_point_a = self.act_quantizer.scale, self.act_quantizer.zero_point
                scale_w, zero_point_w = self.weight_quantizer.scale, self.weight_quantizer.zero_point
                if self.use_symmetric:
                    out = scale_a * scale_w.view(self.scale_view_shape) * self.app_fwd_func(input_int, weight_int, bias=None, **self.fwd_kwargs, grad_choice=self.grad_choice)
                else:
                    out = scale_a * scale_w.view(self.scale_view_shape) * (
                        self.app_fwd_func(input_int, weight_int, bias=None, **self.fwd_kwargs, grad_choice=self.grad_choice)
                        - self.fwd_func(zero_point_a.expand_as(input_int), weight_int, bias=None, **self.fwd_kwargs)
                        - self.fwd_func(input_int, zero_point_w.expand_as(weight_int), bias=None, **self.fwd_kwargs)
                        + self.fwd_func(zero_point_a.expand_as(input_int), zero_point_w.expand_as(weight_int), bias=None, **self.fwd_kwargs)
                    )
                if self.bias is not None:
                    out += self.bias.view(self.bias_view_shape)
        return out

    def set_app_state(self, weight_quant: bool, act_quant: bool, use_appmult: bool):
        self.use_weight_quant = torch.tensor(weight_quant, dtype=torch.bool)
        self.use_act_quant = torch.tensor(act_quant, dtype=torch.bool)
        self.use_appmult = torch.tensor(use_appmult, dtype=torch.bool)

    def get_app_state(self):
        return self.use_weight_quant.item(), self.use_act_quant.item(), self.use_appmult.item()

    def set_observers_status(self, enable_observers: bool):
        self.weight_quantizer.set_observers_status(enable_observers)
        self.act_quantizer.set_observers_status(enable_observers)

    def use_new_observer(self, observer_str: str):
        self.weight_quantizer.use_new_observer(observer_str)
        self.act_quantizer.use_new_observer(observer_str)

    def add_appmult_calibrator(self):
        self.am_scale = nn.Parameter(torch.ones(self.scale_view_shape, dtype=torch.float32, device='cuda'), requires_grad=True)
        self.am_bias = nn.Parameter(torch.zeros(self.scale_view_shape, dtype=torch.float32, device='cuda'), requires_grad=True)
    
    def set_layer_id(self, layer_id: int):
        self.layer_id = layer_id
    
    def extra_repr(self):
        # return f'{self._extra_repr}, layer_id: {self.layer_id}, use_weight_quant: {self.use_weight_quant}, use_act_quant: {self.use_act_quant}, use_appmult: {self.use_appmult}'
        return f'{self._extra_repr}, use_weight_quant: {self.use_weight_quant}, use_act_quant: {self.use_act_quant}, use_appmult: {self.use_appmult}'