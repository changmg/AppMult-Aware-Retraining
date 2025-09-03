import logging

from types import SimpleNamespace


GLOB_VAR = SimpleNamespace(
    LOGGER = logging.getLogger('main'), # logger
    DATASET_PATHS = {'cifar10': '/mnt/haas/cmeng/dataset/cifar10/',
                     'cifar100': '/mnt/haas/cmeng/dataset/cifar100/',
                     'imagenet': '/mnt/haas/cmeng/dataset/imagenet/'}, # dataset paths
    APP_MULT_LUTS = None # look up tables for approximate multiplication, initialized in self_ops/ops_py/lookuptable.py
)
