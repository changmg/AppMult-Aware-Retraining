import argparse
import os
import torch
import logging
import sys
import time
import timm

from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import datasets
import models.imagenet
from utils import set_seed, train_model, test_model, report_time_and_speed, print_optimizer_params, get_calibration_data, create_logger
from apptrain.app_model import ApproxModel
from apptrain.app_layer import ApproxLayer
from self_ops import AppMultLookupTables
from apptrain.glob_vars import GLOB_VAR
print_log = GLOB_VAR.LOGGER.info


def parse_args():
    parser = argparse.ArgumentParser(description='running parameters', formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # general parameters for data and model
    parser.add_argument('--seed', default=199608224, type=int, help='random seed for results reproduction')
    parser.add_argument('--pretrained_weights', default='./pretrained/vgg19_bn_cifar10_w4a4_qat_acc_93.52.pth', type=str, help='path to pretrained weights')
    parser.add_argument('--num_workers', default=32, type=int, help='number of workers for data loader')

    # quantization parameters
    parser.add_argument('--channel_wise', action='store_true', help='apply channel_wise quantization for weights')
    parser.add_argument('--nbits_w', default=8, type=int, help='bitwidth for weight quantization')
    parser.add_argument('--nbits_a', default=8, type=int, help='bitwidth for activation quantization')
    parser.add_argument('--use_symmetric', action='store_true', help='use symmetric quantization for weights and activations')
    parser.add_argument('--use_advanced_quant', action='store_true', help='use advanced quantization techniques')

    # approximate multiplier file
    parser.add_argument('--lut_file_name', default='', type=str, help='path to the approximate multiplier file')

    # calibration parameters
    parser.add_argument('--num_samples', default=1024, type=int, help='size of the calibration dataset')

    # retraining parameters
    parser.add_argument('--lr', default=5e-5, type=float, help='learning rate for retraining')
    parser.add_argument('--momentum', default=0.9, type=float, help='momentum for retraining')
    parser.add_argument('--weight_decay', default=0.0, type=float, help='weight decay for retraining')
    parser.add_argument('--epochs', default=10, type=int, help='number of epochs for retraining')
    parser.add_argument('--batch_size', default=128, type=int, help='batch size')
    parser.add_argument('--grad', default='ste', type=str, choices=['ste', 'grad2d', 'grad1d', 'const_scale'], help='gradient choice for retraining, can be "ste" (straight-through estimator) or "grad2d" (difference-based gradient) or "grad1d" (1d gradient) or "const_scale" (constant scale factor for the gradients)')
    parser.add_argument('--hws', default=2, type=int, help='half window size for the difference-based gradient, only used when --grad is "grad2d"')
    parser.add_argument('--linear_layer_noapp', action='store_true', help='not apply approximate multiplication for linear layers; only used for neural networks')

    # log file path
    parser.add_argument('--log', default='./tmp/test.log', type=str, help='path to log file')

    return parser.parse_args()


def calibrate(model, cali_loader):
    model.switch_mode(mode='train')
    print_log('Calibrating...')
    t_start = time.time()
    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(tqdm(cali_loader)):
            data, target = data.cuda(), target.cuda()
            _ = model(data)
    print_log(f'Calibration finished in {time.time() - t_start:.2f} seconds')


def main():
    # parse arguments
    args = parse_args()

    # initialize logger
    logger = create_logger(args.log, name='main')
    print_log = logger.info
    torch.set_printoptions(precision=6)

    # print arguments
    print_log(args)

    # set seed
    set_seed(args.seed)

    # get date and time
    date_time = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    print_log(f'date_time: {date_time}')

    # load model & data
    if args.pretrained_weights.find('imagenet') != -1:
        dataset_name, data_path = 'imagenet', GLOB_VAR.DATASET_PATHS['imagenet']
        t_begin = time.time()
        print_log(f'loading dataset from {data_path}...')
        print_log(f'Use subset of ImageNet dataset with 100K images')
        train_loader, test_loader = datasets.imagenet.build_imagenet_data(batch_size=args.batch_size, workers=args.num_workers, data_path=data_path, use_subset=True)
        print_log(f'loading dataset time: {time.time() - t_begin:.2f}s')
        if args.pretrained_weights.find('resnet18') != -1:
            fp_model, model_name = models.imagenet.resnet.resnet18(), 'resnet18'
        elif args.pretrained_weights.find('vit_small') != -1:
            fp_model, model_name = timm.create_model('vit_small_patch16_224'), 'vit_small'
        elif args.pretrained_weights.find('vit_base') != -1:
            fp_model, model_name = timm.create_model('vit_base_patch16_224.augreg2_in21k_ft_in1k'), 'vit_base'
        elif args.pretrained_weights.find('swin_small') != -1:
            fp_model, model_name = timm.create_model('swin_small_patch4_window7_224.ms_in22k_ft_in1k'), 'swin_small'
        elif args.pretrained_weights.find('gcvit_xxtiny') != -1:
            fp_model, model_name = timm.create_model('gcvit_xxtiny'), 'gcvit_xxtiny'
        elif args.pretrained_weights.find('deit_small') != -1:
            fp_model, model_name = timm.create_model('deit_small_distilled_patch16_224.fb_in1k'), 'deit_small'
        else:
            raise ValueError(f'Unknown model: {args.pretrained_weights}')
    else:
        raise ValueError(f'Unknown dataset: {args.data_path}')

    # report fp model accuracy
    fp_model.load_state_dict(torch.load(args.pretrained_weights, map_location='cuda', weights_only=True))
    # print_log(f'fp_model: (acc@1, acc@5, loss) = {test_model(model=fp_model, test_loader=test_loader)}')

    # prepare approximate multiplication lookup tables
    assert args.nbits_w == args.nbits_a, f'weight and activation quantization bitwidth should be the same, but got {args.nbits_w} and {args.nbits_a}'
    assert args.lut_file_name != '' and os.path.exists(args.lut_file_name), f'lookup table file {args.lut_file_name} does not exist'
    GLOB_VAR.APP_MULT_LUTS = AppMultLookupTables(file_name=args.lut_file_name, quantization_bit=args.nbits_w, use_signed=args.use_symmetric, 
                                                 grad_choice=args.grad, half_window_size=args.hws)

    # quantize model
    wq_params = {'n_bits': args.nbits_w, 'channel_wise': args.channel_wise, 'use_symmetric': args.use_symmetric}
    aq_params = {'n_bits': args.nbits_a, 'channel_wise': False, 'use_symmetric': args.use_symmetric}
    print_log(f'quantization parameters for weights: {wq_params}')
    print_log(f'quantization parameters for activations: {aq_params}')
    app_model = ApproxModel(fp_model=fp_model, weight_quant_params=wq_params, act_quant_params=aq_params, grad_choice=args.grad).cuda()
    # Here, we follow the routine of TransAxx paper for a fair comparison. When initializing the quantization parameters, no approximate multiplication is applied.
    app_model.set_app_state(weight_quant=True, act_quant=True, use_appmult=False, linear_layer_no_appmult=args.linear_layer_noapp)

    # initialize quantization parameters
    if args.use_advanced_quant:
        app_model.use_new_observer(observer_type='mse', moving_average=True)
    else:
        app_model.use_new_observer(observer_type='minmax', moving_average=True)
    calibrate(model=app_model, cali_loader=train_loader)
    app_model.switch_mode(mode='eval')
    print_log(f'app_model after initializing quantization parameters: (acc@1, acc@5, loss) = {test_model(app_model, test_loader)}')

    # prepare for quantization-aware training
    if args.use_advanced_quant:
        app_model.use_new_observer(observer_type='learned_clipping', moving_average=True)
    # activate approximate multiplication
    app_model.set_app_state(weight_quant=True, act_quant=True, use_appmult=True, linear_layer_no_appmult=args.linear_layer_noapp)
    app_model.switch_mode(mode='eval')
    print_log(f'app_model after replacing approximate multipliers: (acc@1, acc@5, loss) = {test_model(app_model, test_loader)}')

    # train
    optimizer = torch.optim.Adam(app_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    print_log(f'optimizer: {optimizer}')
    t_begin = time.time()
    for epoch in range(args.epochs):
        print_log(f'AppTrain Epoch {epoch}: Learning rate: {optimizer.param_groups[0]["lr"]}')
        app_model.switch_mode(mode='train')
        train_model(app_model, train_loader, optimizer, epoch, tensorboard_writer=None)
        app_model.switch_mode(mode='eval')
        print_log(f'(acc@1, acc@5, loss) = {test_model(app_model, test_loader, epoch, tensorboard_writer=None)}')
        report_time_and_speed(t_begin, epoch, args.epochs, len(train_loader))


if __name__ == '__main__':
    main()