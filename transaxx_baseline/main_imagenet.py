import argparse
import timm
import logging
import os
import sys
from termcolor import colored

from classification.utils import *
from classification.ptflops import get_model_complexity_info
from classification.ptflops.pytorch_ops import linear_flops_counter_hook
from classification.train import train_one_epoch


def parse_args():
    parser = argparse.ArgumentParser(description='running parameters', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    # general parameters for data and model
    parser.add_argument('--model_name', default='vit_small_patch16_224', type=str, help='model name, can be one of [vit_small_patch16_224, deit_small_distilled_patch16_224.fb_in1k, swin_small_patch4_window7_224.ms_in22k_ft_in1k, gcvit_xxtiny]')
    parser.add_argument('--appmult', default='mul8s_1KV9', type=str, help='approximate multiplier name, can be one of [mul8s_1KV9, mul8s_1L2H, mul8s_1L2L]')
    # parser.add_argument('--log', default='./tmp/test.log', type=str, help='path to log file')
    return parser.parse_args()


def main():
    args = parse_args()

    # load model
    device = 'cuda'
    model = timm.create_model(args.model_name).to(device)
    # model = timm.create_model(args.model_name, pretrained=True).to(device)
    # torch.save(model.state_dict(), f'{./models/args.model_name}.pth')
    # assert 0
    model.load_state_dict(torch.load('models/' + args.model_name + '.pth', weights_only=True))

    # load dataset
    val_data, calib_data = imagenet_data_loader('/mnt/haas/cmeng/dataset/imagenet/', batch_size=128)

    # evaluate initial model
    criterion = torch.nn.CrossEntropyLoss().to(device)
    top1, top5 = evaluate_imagenet(model, val_data, criterion, print_freq=1000, device = device)

    # use accurate  
    linear_layers = [(name, module) for name, module in model.named_modules() if (isinstance(module, torch.nn.Linear) or  isinstance(module, AdaPT_Linear)) and ("head" not in name and "reduction" not in name)]
    print(f"linear_layers: {linear_layers}")
    print(f"length: {len(linear_layers)}")
    axx_list = [{'axx_mult' : 'mul8s_acc', 'axx_power' : 1.0, 'quant_bits' : 8, 'fake_quant' : False}]*len(linear_layers)
    start = time.time()
    replace_linear_layers(model,  AdaPT_Linear, axx_list, 0, 0, layer_count=[0], returned_power = [0], initialize = True)  
    print('Time to compile cuda extensions: ', time.time()-start)
    # print(f"before calibration")
    # top1, top5 = evaluate_imagenet(model, val_data, criterion, print_freq=1000, device = device)

    # calibrate the model
    with torch.no_grad():
        stats = collect_stats(model, calib_data, num_batches=2, device=device)
        amax = compute_amax(model, method="percentile", percentile=99.99, device=device)
    print(f"after calibration")
    top1, top5 = evaluate_imagenet(model, val_data, criterion, print_freq=1000, device = device)

    # hook our custom axx_layers in the appropriate flop counters, i.e. AdaPT_Linear : linear_flops_counter_hook
    with torch.cuda.device(0):
        total_macs, total_params, layer_specs = get_model_complexity_info(model, (3, 224, 224),as_strings=False, print_per_layer_stat=True,
        custom_modules_hooks={AdaPT_Linear : linear_flops_counter_hook}, 
        param_units='M', flops_units='MMac',
        verbose=True)
    print(f'Computational complexity:  {total_macs/1000000:.2f} MMacs')
    print(f'Number of parameters::  {total_params/1000000:.2f} MParams')

    # apply approximate multipliers
    axx_list = [{'axx_mult' : args.appmult, 'axx_power' : 0.7082, 'quant_bits' : 8, 'fake_quant' : False}] * len(linear_layers)
    returned_power = [0]
    replace_linear_layers(model,  AdaPT_Linear, axx_list, total_macs, total_params, layer_count=[0], returned_power = returned_power, initialize = False)  
    print(f"after axmul replacement")
    top1, top5 = evaluate_imagenet(model, val_data, criterion, print_freq=1000, device = device)

    # train the model
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-5)
    start = time.time()
    for epoch_id in range(5):
        train_one_epoch(model=model, criterion=criterion, optimizer=optimizer, data_loader=calib_data, device=device, epoch=epoch_id, print_freq=10)
        top1, top5 = evaluate_imagenet(model, val_data, criterion, print_freq=1000, device = device)
        print('Elapsed time: ', time.time()-start)


if __name__ == '__main__':
    main()