import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import transformers

import models
from apptrain.app_layer import ApproxLayer
from apptrain.glob_vars import GLOB_VAR
print_log = GLOB_VAR.LOGGER.info


class ApproxModel(nn.Module):
    def __init__(self, fp_model: nn.Module, weight_quant_params: dict = {'n_bits': 8, 'channel_wise': True}, act_quant_params: dict = {'n_bits': 8, 'channel_wise': False}, grad_choice: str = 'ste'):
        """
        Initialize the ApproxModel with a given model and quantization parameters.
        :param model: The model to be quantized, should be a subclass of nn.Module.
        :param weight_quant_params: Dictionary containing quantization parameters for weights, keyed by 'n_bits' and 'channel_wise'.
        :param act_quant_params: Dictionary containing quantization parameters for activations, keyed by 'n_bits' and 'channel_wise' (channel_wise should be always False for activations).
        :param grad_choice: The gradient choice for quant, can be 'ste' (straight-through estimator) or 'diff' (difference-based gradient).
        """
        super().__init__()
        assert act_quant_params['channel_wise'] is False, 'channel_wise should be False for activation quantization'
        assert weight_quant_params['use_symmetric'] == act_quant_params['use_symmetric'], 'weight and activation quantization should have the same use_symmetric setting'
        self.model = fp_model
        self.app_module_replace(self.model, weight_quant_params, act_quant_params, grad_choice)
        self.app_layers = self.collect_app_layers()
        self.rename_app_layers(self.app_layers)

    def app_module_replace(self, module: nn.Module, weight_quant_params: dict, act_quant_params: dict, grad_choice: str):
        """
        Recursively replace the normal conv2d and Linear layer to ApproxLayer
        :param module: nn.Module with nn.Conv2d or nn.Linear in its children
        :param weight_quant_params: quantization parameters like n_bits for weight quantizer
        :param act_quant_params: quantization parameters like n_bits for activation quantizer
        :param grad_choice: The gradient choice for quant, can be 'ste' (straight-through estimator) or 'diff' (difference-based gradient).
        """
        import transformers.models.llama.modeling_llama as modeling_llama
        import transformers.models.opt.modeling_opt as modeling_opt
        for name, child_module in module.named_children():
            if isinstance(child_module, nn.Conv2d): # quantize conv2d layers
                setattr(module, name, ApproxLayer(org_module=child_module, name=name, weight_quant_params=weight_quant_params, act_quant_params=act_quant_params, grad_choice=grad_choice))
            elif isinstance(child_module, nn.Linear): # quantize linear layers
                if name == 'lm_head':
                    # for opt & llama-3.2, skip "lm_head" linear layer; otherwise, lm_eval will fail
                    print_log(f'Skipping quantizing lm_head linear layer: {child_module}')
                    continue
                setattr(module, name, ApproxLayer(org_module=child_module, name=name, weight_quant_params=weight_quant_params, act_quant_params=act_quant_params, grad_choice=grad_choice))
            elif isinstance(child_module, (
                    nn.MaxPool2d, nn.AdaptiveAvgPool2d, nn.AvgPool2d, timm.layers.adaptive_avgmax_pool.SelectAdaptivePool2d,
                    nn.ReLU, nn.GELU, nn.modules.activation.Softmax, timm.layers.activations.GELU, timm.layers.activations.Sigmoid,
                    nn.Dropout, nn.Identity, timm.layers.drop.DropPath,
                    nn.BatchNorm2d, timm.layers.norm.LayerNorm, nn.modules.normalization.LayerNorm,
                    timm.layers.pos_embed_rel.RelPosBias, # from gcvit
                    nn.modules.sparse.Embedding, modeling_llama.LlamaRotaryEmbedding, nn.modules.activation.SiLU, modeling_llama.LlamaRMSNorm # from llama-3.2
                )): # skip these layers
                continue
            elif isinstance(child_module, (
                    nn.Sequential, 
                    models.imagenet.resnet.BasicBlock, models.imagenet.resnet.Bottleneck, 
                    models.cifar.date_version.BasicBlock, models.cifar.date_version.BottleNeck, 
                    timm.layers.PatchEmbed, timm.models.vision_transformer.Block, timm.layers.attention.Attention, timm.layers.mlp.Mlp, # from vit
                    timm.models.swin_transformer.SwinTransformerStage, timm.models.swin_transformer.SwinTransformerBlock, timm.models.swin_transformer.WindowAttention, timm.models.swin_transformer.PatchMerging, timm.layers.classifier.ClassifierHead, # from swin transformer
                    timm.models.gcvit.Stem, timm.models.gcvit.Downsample2d, timm.models.gcvit.MbConvBlock, timm.layers.squeeze_excite.SEModule, timm.models.gcvit.GlobalContextVitStage, timm.models.gcvit.FeatureBlock, torch.nn.modules.container.ModuleList, timm.models.gcvit.GlobalContextVitBlock, timm.models.gcvit.WindowAttentionGlobal, # from gcvit
                    modeling_llama.LlamaModel, modeling_llama.LlamaDecoderLayer, modeling_llama.LlamaSdpaAttention, modeling_llama.LlamaMLP, # from llama-3.2
                    modeling_opt.OPTModel, modeling_opt.OPTDecoder, modeling_opt.OPTDecoderLayer, modeling_opt.OPTAttention # from opt
                )): # recursively quantize the children of these layers
                self.app_module_replace(child_module, weight_quant_params, act_quant_params, grad_choice)
            else:
                raise ValueError(f'Unknown module for quantization: {child_module}, type: {type(child_module)}')

    def collect_app_layers(self):
        self.app_layers = []
        def collect_app_layers_rec(self, curr_module: nn.Module):
            for _, child_module in curr_module.named_children():
                if isinstance(child_module, ApproxLayer):
                    self.app_layers += [child_module]
                else:
                    collect_app_layers_rec(self, child_module)
        collect_app_layers_rec(self, curr_module=self.model)
        return self.app_layers

    def rename_app_layers(self, app_layers):
        assert app_layers is not None
        for i, app_layer in enumerate(self.app_layers):
            app_layer.set_layer_id(i)

    def forward(self, input):
        return self.model(input)

    def set_app_state(self, weight_quant: bool, act_quant: bool, use_appmult: bool, linear_layer_no_appmult: bool = False):
        print_log(f'Setting app state: weight_quant={weight_quant}, act_quant={act_quant}, use_appmult={use_appmult}, linear_layer_no_appmult={linear_layer_no_appmult}')
        for m in self.model.modules():
            if isinstance(m, ApproxLayer):
                m.set_app_state(weight_quant, act_quant, use_appmult)
        if linear_layer_no_appmult: # if linear layer does not use AppMult (only for neural networks)
            for m in self.model.modules():
                if isinstance(m, ApproxLayer) and m.fwd_func == F.linear:
                    m.set_app_state(weight_quant, act_quant, use_appmult=False)

    def set_app_state_lm(self, weight_quant: bool, act_quant: bool, use_appmult: bool, attention_no_appmult: bool = False):
        print_log(f'Setting app state: weight_quant={weight_quant}, act_quant={act_quant}, use_appmult={use_appmult}, attention_no_appmult={attention_no_appmult}')
        for m in self.model.modules():
            if isinstance(m, ApproxLayer):
                m.set_app_state(weight_quant, act_quant, use_appmult)
        # do not apply AppMult to attention layers
        if attention_no_appmult:
            for m in self.model.modules():
                if isinstance(m, ApproxLayer) and m.fwd_func == F.linear:
                    # skip "q_proj", "k_proj", "v_proj" linear layers in attention
                    if m.name in ['q_proj', 'k_proj', 'v_proj', 'out_proj']:
                        # print_log(f'Skipping AppMult for attention linear layer {m}')
                        m.set_app_state(weight_quant, act_quant, use_appmult=False)    

    def get_app_state(self):
        weight_quantized = None
        act_quantized = None
        use_appmult = None
        for m in self.model.modules():
            if isinstance(m, ApproxLayer):
                _weight_quantized, _act_quantized, _use_appmult = m.get_app_state()
                if weight_quantized is None:
                    weight_quantized = _weight_quantized
                else:
                    assert weight_quantized == _weight_quantized, 'inconsistent weight quantization state'
                if act_quantized is None:
                    act_quantized = _act_quantized
                else:
                    assert act_quantized == _act_quantized, 'inconsistent act quantization state'
                if use_appmult is None:
                    use_appmult = _use_appmult
                else:
                    assert use_appmult == _use_appmult, 'inconsistent use_appmult state'
        return weight_quantized, act_quantized, use_appmult

    def set_observers_status(self, enable_observer: bool):
        for m in self.model.modules():
            if isinstance(m, ApproxLayer):
                m.set_observers_status(enable_observer)

    def set_fixed_appmult(self, use_fixed_appmult: bool):
        for m in self.model.modules():
            if isinstance(m, ApproxLayer):
                m.set_fixed_appmult(use_fixed_appmult)

    def print_indicators(self):
        for m in self.model.modules():
            if isinstance(m, ApproxLayer):
                m.print_indicators()

    def get_symmetric_status(self):
        """
        Check if the model is using symmetric quantization for weights and activations.
        :return: True if both weights and activations are using symmetric quantization, False otherwise.
        """
        res = None
        for m in self.model.modules():
            if isinstance(m, ApproxLayer):
                assert hasattr(m, 'weight_quantizer') and hasattr(m, 'act_quantizer'), f'ApproxLayer {m} does not have weight_quantizer or act_quantizer'
                assert m.weight_quantizer.use_symmetric == m.act_quantizer.use_symmetric, f'ApproxLayer {m} has different use_symmetric for weight and activation quantizers'
                if res is None:
                    res = m.weight_quantizer.use_symmetric
                else:
                    assert res == m.weight_quantizer.use_symmetric, f'ApproxLayer {m} has different use_symmetric than previous layers'
        assert res is not None, 'No ApproxLayer found in the model'
        return res

    def compute_num_macs(self, dummy_input):
        # register hook
        for m in self.model.modules():
            if isinstance(m, ApproxLayer):
                m.compute_num_macs()
        # Run a dummy forward pass to activate hooks
        self.eval()
        with torch.no_grad():
            _ = self.forward(dummy_input)
        # Print results
        self.total_macs = 0
        for m in self.model.modules():
            if isinstance(m, ApproxLayer):
                if hasattr(m, "num_macs"):
                    self.total_macs += m.num_macs
                else:
                    raise ValueError(f"no num_macs attribute in {m}")
        print_log(f"Total MACs: {self.total_macs}")

    def switch_mode(self, mode: str):
        """
        Switch the model to the specified mode.
        :param mode: 'train', 'eval', or 'calibration'.
        - 'train': Set the model to training mode and enable observers for ApproxLayer.
        - 'eval': Set the model to evaluation mode and disable observers for ApproxLayer.
        - 'calibration': Set the model to evaluation mode and enable observers for ApproxLayer.
        """
        if mode == 'train':
            self.model.train()
            for m in self.model.modules():
                if isinstance(m, ApproxLayer):
                    m.set_observers_status(enable_observers=True)
        elif mode == 'eval':
            self.model.eval()
            for m in self.model.modules():
                if isinstance(m, ApproxLayer):
                    m.set_observers_status(enable_observers=False)
        elif mode == 'calibration':
            self.model.eval()
            for m in self.model.modules():
                if isinstance(m, ApproxLayer):
                    m.set_observers_status(enable_observers=True)
        else:
            raise ValueError(f'Unknown mode: {mode}. Use "train", "eval", or "calibration".')

    def use_new_observer(self, observer_type: str, moving_average: bool):
        print_log(f'Using new observer: {observer_type}, moving_average: {moving_average}')
        for m in self.model.modules():
            if isinstance(m, ApproxLayer):
                if observer_type == 'minmax':
                    m.weight_quantizer.use_new_observer('minmax')
                    if moving_average:
                        m.act_quantizer.use_new_observer('moving_average_minmax')
                    else:
                        m.act_quantizer.use_new_observer('minmax')
                elif observer_type == 'mse':
                    m.weight_quantizer.use_new_observer('mse')
                    assert not moving_average, 'mse observer does not support moving average'
                    m.act_quantizer.use_new_observer('mse')
                elif observer_type == 'learned_clipping':
                    m.weight_quantizer.use_new_observer('learned_clipping')
                    if moving_average:
                        m.act_quantizer.use_new_observer('moving_average_learned_clipping')
                    else:
                        m.act_quantizer.use_new_observer('learned_clipping')
                else:
                    raise ValueError(f'Unsupported observer type: {observer_type}')
    
    def add_appmult_calibrator(self):
        for m in self.model.modules():
            if isinstance(m, ApproxLayer):
                m.add_appmult_calibrator()

    def print_appmult_calibrators(self):
        for m in self.model.modules():
            if isinstance(m, ApproxLayer):
                print_log(f'layer_id = {m.layer_id}, scale_logit = {m.scale_logit}')

    def set_first_layer_to_8bit(self):
        module_list = []
        for m in self.model.modules():
            if isinstance(m, ApproxLayer):
                module_list += [m]
        module_list[0].weight_quantizer.bitwidth_refactor(8)
        module_list[0].act_quantizer.bitwidth_refactor(8)
        settings.LOGGER.info('set first layer to 8-bit')
        settings.LOGGER.info(f'first layer: {module_list[0]}')

    def set_first_and_last_layers_to_8bit(self):
        module_list = []
        for m in self.model.modules():
            if isinstance(m, ApproxLayer):
                module_list += [m]
        module_list[0].weight_quantizer.bitwidth_refactor(8)
        module_list[0].act_quantizer.bitwidth_refactor(8)
        module_list[-1].weight_quantizer.bitwidth_refactor(8)
        module_list[-1].act_quantizer.bitwidth_refactor(8)
        settings.LOGGER.info('set first and last layer to 8-bit')

    def extra_repr(self):
        return self.model.extra_repr()