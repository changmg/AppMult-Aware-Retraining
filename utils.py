import random
import os
import numpy as np
import torch
import torch.nn as nn
import time
import logging
import sys
from tqdm import tqdm
from termcolor import colored

from apptrain.glob_vars import GLOB_VAR
print_log = GLOB_VAR.LOGGER.info


def set_seed(seed=1005):
    """ set seed for reproducibility
    Args:
        seed: random seed
    Returns: 
        None
    """
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'


def train_model(model, train_loader, optimizer, epoch, tensorboard_writer=None):
    """ train model on train dataset
    Args:
        model: model to train
        train_loader: train dataloader
        optimizer: optimizer
        epoch: current epoch
    """
    model.train()
    model.cuda()
    criterion = torch.nn.CrossEntropyLoss()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.cuda(), target.cuda()
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        if tensorboard_writer is not None:
            tensorboard_writer.add_scalar('Loss/train_loss1', loss, epoch)
        loss.backward()
        optimizer.step()
        if batch_idx != 0 and batch_idx % 50 == 0:
            print_log(f'Train Epoch {epoch}: [{batch_idx * len(data)}/{len(train_loader.dataset)}]\tloss: {loss.item()}')
    print_log(f'Train Epoch {epoch}: [{len(train_loader.dataset)}/{len(train_loader.dataset)}]\tloss: {loss.item()}')


def test_model(model, test_loader, epoch=-1, tensorboard_writer=None):
    """ test model on test dataset
    Args:
        model: model to test
        test_loader: test dataloader
    Returns: 
        top1_acc: top1 accuracy
        top5_acc: top5 accuracy
    """
    model.cuda()
    model.eval()
    correct_1 = 0.0
    correct_5 = 0.0
    test_loss = 0.0
    with torch.no_grad():
        for batch_idx, (image, label) in enumerate(tqdm(test_loader, desc="Testing model")):
            image = image.cuda()
            label = label.cuda()
            output = model(image)
            criterion = nn.CrossEntropyLoss()

            loss = criterion(output, label)
            test_loss += loss.item()

            _, pred = output.topk(5, 1, largest=True, sorted=True)
            label = label.view(label.size(0), -1).expand_as(pred)
            correct = pred.eq(label).float()
            correct_1 += correct[:, :1].sum()
            correct_5 += correct[:, :5].sum()

    acc1 = correct_1 / len(test_loader.dataset)
    acc5 = correct_5 / len(test_loader.dataset)
    test_loss /= (batch_idx + 1)
    if tensorboard_writer is not None:
        tensorboard_writer.add_scalar('Loss/test_loss1', test_loss, epoch)
        tensorboard_writer.add_scalar('Accuracy/Top1', acc1, epoch)

    return acc1, acc5, test_loss


def report_time_and_speed(t_begin, epoch, epochs, len_train_loader):
    elapse_time = time.time() - t_begin
    speed_epoch = elapse_time / (epoch + 1)
    speed_batch = speed_epoch / len_train_loader
    eta = speed_epoch * epochs - elapse_time
    print_log("Elapsed {:.2f}s, {:.2f} s/epoch, {:.2f} s/batch, ets {:.2f}s\n".format(
        elapse_time, speed_epoch, speed_batch, eta))


def tensor_to_str(x: torch.Tensor, threshold: int=10) -> str:
    """ convert tensor to string
    Args:
        x: tensor
    Returns: 
        str_x: string representation of tensor
    """
    torch.set_printoptions(threshold=threshold)
    str_x = str(x.cpu().detach().squeeze())
    return str_x


def print_optimizer_params(optimizer, model):
    # collect optimizer’s parameters
    opt_params = {p for group in optimizer.param_groups for p in group['params']}
    # print only those parameters, with name, shape and dtype
    for name, param in model.named_parameters():
        if param in opt_params:
            shape_str = str(tuple(param.shape))      # or simply: str(param.shape)
            print_log(f"{name:30} | shape={shape_str:15} | dtype={param.dtype}")


def get_calibration_data(train_loader: torch.utils.data.DataLoader, num_samples: int, input_only: bool):
    """
    Get calibration data from the training loader.
    Args:
        train_loader (torch.utils.data.DataLoader): DataLoader for the training dataset.
        num_samples (int): Number of samples to retrieve.
        input_only (bool): If True, only return inputs; if False, return inputs and targets.
    Returns:
        torch.Tensor: Calibration data (inputs and optionally targets).
    """
    train_data = []
    if input_only is False:
        train_targets = []
    for batch in train_loader:
        train_data.append(batch[0])
        if input_only is False:
            train_targets.append(batch[1])
        if len(train_data) * batch[0].size(0) >= num_samples:
            break
    return torch.cat(train_data, dim=0)[:num_samples] if input_only else \
           (torch.cat(train_data, dim=0)[:num_samples], torch.cat(train_targets, dim=0)[:num_samples])


def create_logger(file_name: str, name: str =''):
    """ Create a logger that logs to both console and file.
    Args:
        file_name (str): The name of the log file.
        name (str): The name of the logger.
    Returns:
        logger (logging.Logger): Configured logger instance.
    """
    # create directory if not exists
    os.makedirs(os.path.dirname(file_name), exist_ok=True)
    # create logger
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    # create formatter
    fmt = '[%(asctime)s %(name)s] (%(filename)s %(lineno)d): %(levelname)s %(message)s'
    color_fmt = colored('[%(asctime)s %(name)s]', 'green') + \
                colored('(%(filename)s %(lineno)d)', 'yellow') + ': %(levelname)s %(message)s'
    # create console handlers for master process
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG)
    console_handler.setFormatter(
        logging.Formatter(fmt=color_fmt, datefmt='%Y-%m-%d %H:%M:%S'))
    logger.addHandler(console_handler)
    # create file handlers
    file_handler = logging.FileHandler(file_name, mode='w')
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(fmt=fmt, datefmt='%Y-%m-%d %H:%M:%S'))
    logger.addHandler(file_handler)
    return logger