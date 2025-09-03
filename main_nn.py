import argparse
import os
import torch
import logging
import sys
import time
import timm

from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import my_datasets
import models.cifar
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
    parser.add_argument('--wbits', default=8, type=int, help='bitwidth for weight quantization')
    parser.add_argument('--abits', default=8, type=int, help='bitwidth for activation quantization')
    parser.add_argument('--use_symmetric', action='store_true', help='use symmetric quantization for weights and activations')
    parser.add_argument('--use_advanced_quant', action='store_true', help='use advanced quantization techniques')

    # approximate multiplier file
    parser.add_argument('--lut_file_name', default='', type=str, help='path to the approximate multiplier file')

    # retraining parameters
    parser.add_argument('--lr', default=1e-3, type=float, help='learning rate for retraining')
    parser.add_argument('--momentum', default=0.9, type=float, help='momentum for retraining')
    parser.add_argument('--weight_decay', default=0.0, type=float, help='weight decay for retraining')
    parser.add_argument('--epochs', default=30, type=int, help='number of epochs for retraining')
    parser.add_argument('--batch_size', default=64, type=int, help='batch size')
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
    if args.pretrained_weights.find('cifar100') != -1:
        dataset_name, data_path, num_classes = 'cifar100', GLOB_VAR.DATASET_PATHS['cifar100'], 100
        print_log(f'loading dataset from {data_path}...')
        train_loader, test_loader, train_loader_no_aug = my_datasets.cifar_date_version.get_cifar100(batch_size=args.batch_size, num_workers=args.num_workers, data_root=data_path)
        if args.pretrained_weights.find('resnet34') != -1:
            fp_model, model_name = models.cifar.date_version.resnet34(num_classes=num_classes), 'resnet34'
        elif args.pretrained_weights.find('resnet50') != -1:
            fp_model, model_name = models.cifar.date_version.resnet50(num_classes=num_classes), 'resnet50'
        else:
            raise ValueError(f'Unknown model: {args.pretrained_weights}')
    elif args.pretrained_weights.find('cifar10') != -1:
        dataset_name, data_path, num_classes = 'cifar10', GLOB_VAR.DATASET_PATHS['cifar10'], 10
        print_log(f'loading dataset from {data_path}...')
        train_loader, test_loader, train_loader_no_aug = my_datasets.cifar_date_version.get_cifar10(batch_size=args.batch_size, num_workers=args.num_workers, data_root=data_path)
        if args.pretrained_weights.find('vgg19') != -1:
            fp_model, model_name = models.cifar.date_version.VGG('VGG19', num_classes=num_classes), 'vgg19'
        elif args.pretrained_weights.find('resnet18') != -1:
            fp_model, model_name = models.cifar.date_version.resnet18(num_classes=num_classes), 'resnet18'
        elif args.pretrained_weights.find('resnet34') != -1:
            fp_model, model_name = models.cifar.date_version.resnet34(num_classes=num_classes), 'resnet34'
        elif args.pretrained_weights.find('resnet50') != -1:
            fp_model, model_name = models.cifar.date_version.resnet50(num_classes=num_classes), 'resnet50'
        else:
            raise ValueError(f'Unknown model: {args.pretrained_weights}')
    else:
        raise ValueError(f'Unknown dataset: {args.data_path}')

    # report fp model accuracy
    fp_model.load_state_dict(torch.load(args.pretrained_weights, map_location='cuda', weights_only=True))
    print_log(f'fp_model: (acc@1, acc@5, loss) = {test_model(model=fp_model, test_loader=test_loader)}')

    # prepare approximate multiplication lookup tables
    assert args.wbits == args.abits, f'weight and activation quantization bitwidth should be the same, but got {args.wbits} and {args.abits}'
    assert args.lut_file_name != '' and os.path.exists(args.lut_file_name), f'lookup table file {args.lut_file_name} does not exist'
    GLOB_VAR.APP_MULT_LUTS = AppMultLookupTables(file_name=args.lut_file_name, quantization_bit=args.wbits, use_signed=args.use_symmetric, grad_choice=args.grad, half_window_size=args.hws)

    # quantize model
    wq_params = {'n_bits': args.wbits, 'channel_wise': args.channel_wise, 'use_symmetric': args.use_symmetric}
    aq_params = {'n_bits': args.abits, 'channel_wise': False, 'use_symmetric': args.use_symmetric}
    print_log(f'quantization parameters for weights: {wq_params}')
    print_log(f'quantization parameters for activations: {aq_params}')
    app_model = ApproxModel(fp_model=fp_model, weight_quant_params=wq_params, act_quant_params=aq_params, grad_choice=args.grad).cuda()
    app_model.set_app_state(weight_quant=True, act_quant=True, use_appmult=True, linear_layer_no_appmult=args.linear_layer_noapp)

    # initialize quantization parameters
    if args.use_advanced_quant:
        app_model.use_new_observer(observer_type='mse', moving_average=True)
    else:
        app_model.use_new_observer(observer_type='minmax', moving_average=True)
    calibrate(model=app_model, cali_loader=train_loader_no_aug)

    # prepare for quantization-aware training
    if args.use_advanced_quant:
        app_model.use_new_observer(observer_type='learned_clipping', moving_average=True)
    app_model.switch_mode(mode='eval')
    print_log(f'app_model after initializing quantization parameters: (acc@1, acc@5, loss) = {test_model(app_model, test_loader)}')

    # train
    optimizer = torch.optim.Adam(app_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    print_log(f'optimizer: {optimizer}')
    # print_log(f'scheduler: {scheduler}')
    t_begin = time.time()
    for epoch in range(args.epochs):
        if epoch in [10, 20]:
            optimizer.param_groups[0]['lr'] *= 0.5
        print_log(f'AppTrain Epoch {epoch}: Learning rate: {optimizer.param_groups[0]["lr"]}')
        app_model.switch_mode(mode='train')
        train_model(app_model, train_loader, optimizer, epoch, tensorboard_writer=None)
        app_model.switch_mode(mode='eval')
        # scheduler.step()
        print_log(f'(acc@1, acc@5, loss) = {test_model(app_model, test_loader, epoch, tensorboard_writer=None)}')
        report_time_and_speed(t_begin, epoch, args.epochs, len(train_loader))


if __name__ == '__main__':
    main()
