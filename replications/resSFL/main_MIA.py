##################################################################################
#
# serves for the replication of the resSFL paper
# trains the split federated model (client-side + server-side) and saves checkpoints
# based on https://github.com/zlijingtao/ResSFL/blob/main/main_MIA.py
# defaults = baseline setting: SFL-V1, ResNet-18, 5 clients, CIFAR-10,
#   no attacker-aware training, no bottleneck, no defences
# run with:  python main_MIA.py            (all defaults)
#      or:   python main_MIA.py --random_seed 124 --cutlayer 5   (override single values)
##################################################################################
#
# CHANGES FROM THE ORIGINAL SCRIPT:
# changed defaults: --arch vgg11_bn -> CifarResNet18, --cutlayer 4 -> 3,
#   --num_client 1 -> 5, --scheme V2_epoch -> V1_epoch, --learning_rate 0.01 -> 0.05,
#   --folder saves -> saves/baseline
# --arch and --scheme restricted to the values supported by the modified MIA_torch.py
# --filename no longer required: if not given, a name is built from the settings
#   (e.g. CifarResNet18_cut3_V1_epoch_5c_cifar10_seed123)
# removed unused imports (matplotlib, logging, datasets_torch, setup_logger)
# removed the "# %%" notebook cell markers
# added an if __name__ == "__main__" guard (required for DataLoader workers on macOS/Windows)
##################################################################################

import torch
import numpy as np
import MIA_torch
# [REMOVED] import matplotlib.pyplot as plt, import logging, from datasets_torch import *,
#           from utils import setup_logger  (not used in this script)

import argparse

parser = argparse.ArgumentParser(description='SFL training for the ResSFL replication')

# training setting ()
# [CHANGED] default architecture + restricted choices (ResNet family only)
parser.add_argument('--arch', default="CifarResNet18", type=str, choices=["CifarResNet18", "resnet20", "resnet32"],
                    help='model architecture')
# [CHANGED] default cut layer 4 -> 3 (CifarResNet18: stem + stage 1 on the client, smashed data 64x32x32)
parser.add_argument('--cutlayer', default=3, type=int, help='number of layers in local')
parser.add_argument('--batch_size', default=128, type=int, help='training batch size')
# [CHANGED] no longer required; built from the settings if not given (see below)
parser.add_argument('--filename', default=None, type=str, help='name of the save folder of this run')
# [CHANGED] default folder saves -> saves/baseline
parser.add_argument('--folder', default="saves/baseline", type=str, help='parent folder of the save folder')
# [CHANGED] default number of clients 1 -> 5
parser.add_argument('--num_client', default=5, type=int, help='number of client')
parser.add_argument('--num_epochs', default=200, type=int, help='number of epochs')
# [CHANGED] default learning rate 0.01 -> 0.05 (value used in the paper)
parser.add_argument('--learning_rate', default=0.05, type=float, help='Learning Rate for server-side model')
parser.add_argument('--dataset_portion', default=1.0, type=float, help='dataset_portion')
parser.add_argument('--client_sample_ratio', default=1.0, type=float, help='client_sample_ratio')
parser.add_argument('--noniid', default=1.0, type=float, help='noniid_ratio, if = 0.1, meaning 1 out of 10 class per client')
parser.add_argument('--local_lr', default=-1, type=float, help='Learning Rate for client-side model (-1 = same as server)')
parser.add_argument('--dataset', default="cifar10", type=str, help='dataset')
# [CHANGED] default scheme V2_epoch -> V1_epoch + restricted choices (V1 only)
parser.add_argument('--scheme', default="V1_epoch", type=str, choices=["V1_epoch", "V1_batch"],
                    help='SFL scheme: V1_epoch (client averaging per epoch) or V1_batch (per batch)')

#regularization setting ()  -> defaults = no attacker-aware training, no defence, no bottleneck
parser.add_argument('--regularization', default="None", type=str, help='apply regularization in multi-client training.')
parser.add_argument('--regularization_strength', default=0, type=float, help='regularization_strength of regularization in multi-client training.')
parser.add_argument('--ssim_threshold', default=0.0, type=float, help='regularization threshold for the SSIM score.')
parser.add_argument('--gan_AE_type', default="custom", type=str, help='the name of the AE used in GAN_adv (only used with gan_adv regularization)')
parser.add_argument('--gan_loss_type', default="SSIM", type=str, help='loss type of training defensive decoder: SSIM or MSE')
parser.add_argument('--bottleneck_option', default="None", type=str, help='set bottleneck option')
parser.add_argument('--optimize_computation', default=1, type=int, help='set interval N to optimize_computation')
parser.add_argument('--decoder_sync', action='store_true', default=False, help='if True, we sync decoder')

#training dataset setting ()
parser.add_argument('--load_from_checkpoint', action='store_true', default=False, help='if True, we load_from_checkpoint')
parser.add_argument('--load_from_checkpoint_server', action='store_true', default=False, help='if True, we load_from_checkpoint for server-side model')
parser.add_argument('--transfer_source_task', default="cifar100", type=str, help='the name of the transfer_source_task, option: cifar10, cifar100')
parser.add_argument('--finetune_freeze_bn', action='store_true', default=False, help='if True, we finetune_freeze_bn')
parser.add_argument('--save_more_checkpoints', action='store_true', default=False, help='if True, we save_more_checkpoints')
parser.add_argument('--initialize_different', action='store_true', default=False, help='if True, we initialze differently for different client')


#training randomseed setting ()
parser.add_argument('--random_seed', default=123, type=int, help='random_seed')


# [ADDED] main guard: needed on macOS/Windows, where DataLoader worker processes (num_workers=4)
# re-import this script; without it every worker would start the training again
if __name__ == "__main__":
    args = parser.parse_args()

    # [ADDED] automatic run name if --filename is not given
    if args.filename is None:
        args.filename = "{}_cut{}_{}_{}c_{}_seed{}".format(args.arch, args.cutlayer, args.scheme, args.num_client,
                                                         args.dataset, args.random_seed)

    random_seed = args.random_seed
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)
    batch_size = args.batch_size
    cutting_layer = args.cutlayer
    num_client = args.num_client
    save_dir_name = "./{}/{}".format(args.folder, args.filename)
    print("Saving to {}".format(save_dir_name))  # [ADDED] show where checkpoints/logs go
    mi = MIA_torch.MIA(args.arch, cutting_layer, batch_size, n_epochs = args.num_epochs, scheme = args.scheme,
                     num_client = num_client, dataset=args.dataset, save_dir=save_dir_name,
                     regularization_option=args.regularization, regularization_strength = args.regularization_strength,
                     initialize_different=args.initialize_different, learning_rate = args.learning_rate, local_lr = args.local_lr, gan_AE_type = args.gan_AE_type,
                     load_from_checkpoint = args.load_from_checkpoint, bottleneck_option = args.bottleneck_option,
                     optimize_computation = args.optimize_computation, decoder_sync = args.decoder_sync,
                     finetune_freeze_bn = args.finetune_freeze_bn, gan_loss_type=args.gan_loss_type, ssim_threshold = args.ssim_threshold,
                     source_task = args.transfer_source_task, load_from_checkpoint_server = args.load_from_checkpoint_server, save_more_checkpoints = args.save_more_checkpoints,
                     dataset_portion = args.dataset_portion, noniid = args.noniid, client_sample_ratio = args.client_sample_ratio)
    mi.logger.debug(str(args))

    log_frequency = 500

    LOG = mi(verbose=True, progress_bar=True, log_frequency=log_frequency)