##################################################################################
#
# trains the split federated model (client-side + server-side) and saves checkpoints for every 50 epochs + epoch with best accuracy
# based on https://github.com/zlijingtao/ResSFL/blob/main/main_MIA.py
# defaults = baseline setting: SFL-V1, ResNet-18, 5 clients, CIFAR-10,
#   no attacker-aware training, no bottleneck, no defences, split at 2nd layer
# run with:  python main_MIA.py            (all defaults)
# was run with seeds: 123, 124, 125, 126, 127
##################################################################################


import torch
import numpy as np
import MIA_torch


import argparse

parser = argparse.ArgumentParser(description='SFL training for the ResSFL replication')

# training setting ()
parser.add_argument('--arch', default="CifarResNet18", type=str, choices=["CifarResNet18", "resnet20", "resnet32"],
                    help='model architecture')
parser.add_argument('--cutlayer', default=2, type=int, help='number of layers in local')
parser.add_argument('--batch_size', default=128, type=int, help='training batch size')
parser.add_argument('--filename', default=None, type=str, help='name of the save folder of this run')
parser.add_argument('--folder', default="saves/baseline", type=str, help='parent folder of the save folder')
parser.add_argument('--num_client', default=5, type=int, help='number of client')
parser.add_argument('--num_epochs', default=200, type=int, help='number of epochs')
parser.add_argument('--learning_rate', default=0.05, type=float, help='Learning Rate for server-side model')
parser.add_argument('--dataset_portion', default=1.0, type=float, help='dataset_portion')
parser.add_argument('--client_sample_ratio', default=1.0, type=float, help='client_sample_ratio')
parser.add_argument('--noniid', default=1.0, type=float, help='noniid_ratio, if = 0.1, meaning 1 out of 10 class per client')
parser.add_argument('--local_lr', default=-1, type=float, help='Learning Rate for client-side model (-1 = same as server)')
parser.add_argument('--dataset', default="cifar10", type=str, help='dataset')
parser.add_argument('--scheme', default="V1_epoch", type=str, choices=["V1_epoch", "V1_batch"],
                    help='SFL scheme: V1_epoch (client averaging per epoch) or V1_batch (per batch)')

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

#fora
parser.add_argument('--fora', action='store_true', default=True, help='train the FORA attacker alongside SFL')
parser.add_argument('--fora_target_client', default=0, type=int, help='client whose smashed data FORA observes')
parser.add_argument('--fora_aux_num', default=5000, type=int, help='number of auxiliary images (first N test images)')
parser.add_argument('--fora_eval_every', default=0, type=int, help='FORA PSNR/SSIM eval every N attacker steps (0 = off)')
parser.add_argument('--fora_acc_every', default=50, type=int, help='server acc on substitute every N attacker steps (0 = off)')

#training randomseed setting ()
parser.add_argument('--random_seed', default=123, type=int, help='random_seed')

if __name__ == "__main__":
    args = parser.parse_args()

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
    print("Saving to {}".format(save_dir_name))  
    mi = MIA_torch.MIA(args.arch, cutting_layer, batch_size, n_epochs=args.num_epochs, scheme=args.scheme,
                   num_client=num_client, dataset=args.dataset, save_dir=save_dir_name,
                   learning_rate=args.learning_rate, local_lr=args.local_lr, random_seed=random_seed,
                   save_more_checkpoints=args.save_more_checkpoints, dataset_portion=args.dataset_portion,
                   noniid=args.noniid, client_sample_ratio=args.client_sample_ratio,
                   fora=args.fora, fora_target_client=args.fora_target_client,
                   fora_kwargs={"aux_num": args.fora_aux_num},
                   fora_eval_every=args.fora_eval_every, fora_acc_every=args.fora_acc_every)
    mi.logger.debug(str(args))

    log_frequency = 500

    LOG = mi(verbose=True, progress_bar=True, log_frequency=log_frequency)