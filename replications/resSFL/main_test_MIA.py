##################################################################################
#
# serves for the replication of the resSFL paper
# runs the model inversion attack (MIA) on a model trained with main_MIA.py
# based on https://github.com/zlijingtao/ResSFL/blob/main/main_test_MIA.py
# defaults = baseline setting, identical to main_MIA.py: SFL-V1, ResNet-18 (cut 3),
#   5 clients, CIFAR-10, no attacker-aware training, no bottleneck, no defences;
#   attacks the best checkpoint with all four decoders L0-L3
# run with:  python main_test_MIA.py           (after python main_MIA.py with the same settings)
#      or:   python main_test_MIA.py --random_seed 124 --gan_AE_type res_normN4C64
# for now with their target set; will need to be rerun with my own
##################################################################################
#
# CHANGES FROM THE ORIGINAL SCRIPT:
# changed defaults so they match main_MIA.py: --arch vgg11_bn -> CifarResNet18,
#   --cutlayer 4 -> 3, --num_client 1 -> 5, --scheme V2_epoch -> V1_epoch,
#   --folder saves -> saves/baseline
# --arch and --scheme restricted to the values supported by the modified MIA_torch.py
# --filename no longer required: if not given, the same name as in main_MIA.py is built
# --test_best is on by default (attack the best checkpoint, as in the paper);
#   use --no-test_best --num_epochs N to attack the checkpoint of epoch N
# --gan_AE_type default custom -> all: runs the attack with L0, L1, L2, L3 one after the
#   other and logs the scores per decoder and the best decoder (lowest MSE)
# attack result folders are renamed after each attack (..._<decoder>_seed<seed>) so the
#   decoders / seeds no longer overwrite each other's reconstructions and model.pt
# added --collude_client: -1 (default) = every non-target client, as in the original;
#   a single id saves time (in V1 all client models are identical after averaging)
# removed the "orig" scheme branch (V1 only) and the dropout / topkprune branches
#   (defences removed from MIA_torch.py)
# --measure_option is skipped with a warning for CifarResNet18 (no get_MAC_param)
# removed unused imports (matplotlib, datasets_torch, duplicate torch); os and rmtree
#   are now imported explicitly (os came from "from datasets_torch import *" before)
# removed commented-out code for generating new target images and mi.train_GAN()
# added an if __name__ == "__main__" guard (required for DataLoader workers on macOS/Windows)
##################################################################################

import os
import logging
import argparse
from shutil import rmtree

import torch
import numpy as np
import MIA_torch
from utils import setup_logger
# [REMOVED] import matplotlib.pyplot as plt, from datasets_torch import *, second "import torch"

# [ADDED] the four inversion models of the paper (L0, L1, L2, L3)
DECODERS = {"conv_normN0C16": "L0", "res_normN0C16": "L1", "res_normN2C32": "L2", "res_normN4C64": "L3"}

parser = argparse.ArgumentParser(description='Model inversion attack for the ResSFL replication')

# match below exactlly the same with the training setting ()
# [CHANGED] defaults = main_MIA.py defaults; arch/scheme restricted to supported values
parser.add_argument('--arch', default="CifarResNet18", type=str, choices=["CifarResNet18", "resnet20", "resnet32"],
                    help='model architecture (same as training)')
parser.add_argument('--cutlayer', default=3, type=int, help='number of layers in local (same as training)')
parser.add_argument('--batch_size', default=128, type=int, help='training batch size')
parser.add_argument('--filename', default=None, type=str, help='name of the save folder of the trained run (default: built from the settings)')
parser.add_argument('--folder', default="saves/baseline", type=str, help='parent folder of the save folder')
parser.add_argument('--num_client', default=5, type=int, help='number of client (same as training)')
parser.add_argument('--num_epochs', default=200, type=int, help='epoch of the checkpoint to attack (only used with --no-test_best)')
# [CHANGED] on by default; --no-test_best switches it off
parser.add_argument('--test_best', action=argparse.BooleanOptionalAction, default=True, help='attack the best checkpoint')
parser.add_argument('--dataset', default="cifar10", type=str, help='dataset (same as training)')
parser.add_argument('--random_seed', default=123, type=int, help='random_seed (same as training, also used in the run name)')
parser.add_argument('--scheme', default="V1_epoch", type=str, choices=["V1_epoch", "V1_batch"], help='SFL scheme (same as training)')
parser.add_argument('--bottleneck_option', default="None", type=str, help='set bottleneck option (same as training)')

# test setting
parser.add_argument('--regularization', default="None", type=str, help='apply regularization in multi-client training.')
parser.add_argument('--regularization_strength', default=0.0, type=float, help='regularization_strength of regularization in multi-client training.')
parser.add_argument('--average_time', default=1, type=int, help='number of time to run the MIA attack for an average performance')
parser.add_argument('--target_client', default=0, type=int, help='id of the target client')
# [ADDED] which client model the attacker uses
parser.add_argument('--collude_client', default=1, type=int, help='id of the colluding client; -1 = every non-target client (original behaviour)')
parser.add_argument('--attack_scheme', default="MIA", type=str, help='the name of the attack scheme, either MIA or MIA_mf')
parser.add_argument('--attack_epochs', default=50, type=int, help='number of epochs for the MIA attack algorithm')
parser.add_argument('--attack_from_later_layer', default=-1, type=int, help='set to greater than -1 if attacking at a later layer')
# [CHANGED] default custom -> all (L0-L3)
parser.add_argument('--gan_AE_type', default="all", type=str, choices=["all"] + list(DECODERS.keys()) + ["custom"],
                    help='attacker decoder: all (= L0, L1, L2, L3) or one decoder name')
parser.add_argument('--attack_loss_type', default="MSE", type=str, help='the type of the loss function used in attack, option: MSE, SSIM')
parser.add_argument('--gan_loss_type', default="SSIM", type=str, help='loss type of training defensive decoder: SSIM or MSE')
parser.add_argument('--MIA_optimizer', default="Adam", type=str, help='the type of the learning algorithm used in attack, option: Adam, SGD')
parser.add_argument('--MIA_lr', default=1e-3, type=float, help='learning rate used in attack.')
parser.add_argument('--save_activation_tensor', action='store_true', default=False, help='if True, we save_activation_tensor.')
parser.add_argument('--attack_confidence_score', action='store_true', default=False, help='if True, we attack confidence score.')
parser.add_argument('--measure_option', action='store_true', default=False, help='if True, we measure the inference and training latency')
parser.add_argument('--noise_aware', action='store_true', default=False, help='if True, we set noise_aware and try to break GAN_noise defense.')
parser.add_argument('--new_log_folder', action='store_true', default=False, help='if True, we set separate folder to store log results name: $regularization_$regularization_strength.')
parser.add_argument('--bhtsne_option', action='store_true', default=False, help='if True, we set bhtsne_option to visualize activation.')


# [ADDED] main guard: needed on macOS/Windows, where DataLoader worker processes (num_workers=4)
if __name__ == "__main__":
    args = parser.parse_args()

    # [ADDED] same automatic run name as main_MIA.py if --filename is not given
    if args.filename is None:
        args.filename = "{}_cut{}_{}_{}c_{}_seed{}".format(args.arch, args.cutlayer, args.scheme, args.num_client,
                                                         args.dataset, args.random_seed)

    # [ADDED] list of decoders to run
    if args.gan_AE_type == "all":
        decoder_list = list(DECODERS.keys())
    else:
        decoder_list = [args.gan_AE_type]

    batch_size = args.batch_size
    cutting_layer = args.cutlayer
    date_list = []
    date_list.append(args.filename)
    num_client = args.num_client
    target_client = args.target_client
    random_seed_list = range(123, 123 + args.average_time)

    # [ADDED] colluding clients to use
    if args.collude_client >= 0:
        collude_list = [args.collude_client]
    elif num_client > 1:
        collude_list = [j for j in range(num_client) if j != target_client]
    else:
        collude_list = [0]

    torch.manual_seed(args.random_seed)
    np.random.seed(args.random_seed)

    if args.attack_confidence_score:
        args.attack_from_later_layer = -1


    for date_0 in date_list:

        if args.test_best:
            args.num_epochs = "best"
        save_dir_name = "./{}/{}".format(args.folder, date_0)
        print("Attacking {} (checkpoint: {})".format(save_dir_name, args.num_epochs))  # [ADDED]
        mi = MIA_torch.MIA(args.arch, cutting_layer, batch_size, n_epochs = args.num_epochs, scheme = args.scheme,
                            num_client = num_client, dataset=args.dataset, save_dir= save_dir_name,
                            gan_AE_type = decoder_list[0], regularization_option=args.regularization, regularization_strength = args.regularization_strength,
                            random_seed = args.random_seed, bottleneck_option = args.bottleneck_option,
                            measure_option = args.measure_option, bhtsne_option = args.bhtsne_option, attack_confidence_score = args.attack_confidence_score,
                            save_activation_tensor = args.save_activation_tensor, gan_loss_type = args.gan_loss_type)

        if args.new_log_folder:
            new_folder_dir = mi.save_dir + '/{}_{}/'.format(args.regularization, args.regularization_strength)
            new_folder_dir = os.path.abspath(new_folder_dir)
            if not os.path.isdir(new_folder_dir):
                os.makedirs(new_folder_dir)
            model_log_file = new_folder_dir + '/MIA.log'
            mi.logger = setup_logger('{}_logger'.format(str(save_dir_name)), model_log_file, level=logging.DEBUG)

        if args.measure_option:
            # Print out the number of MAC operations and Params
            # [CHANGED] CifarResNet18 has no fct get_MAC_param -> skip instead of crashing
            if hasattr(mi.model, "get_MAC_param"):
                c_mac, c_num_param, s_mac, s_num_param = mi.model.get_MAC_param()
                mi.logger.debug("Client Model's Mac and Param are {} and {}".format(c_mac, c_num_param))
                mi.logger.debug("Server Model's Mac and Param are {} and {}".format(s_mac, s_num_param))
            else:
                mi.logger.debug("measure_option: {} has no get_MAC_param, skipped".format(args.arch))

        # [CHANGED] V1 only: per-client checkpoints ("orig" branch removed)
        mi.resume("./{}/{}/checkpoint_f_{}.tar".format(args.folder, date_0, args.num_epochs))

        if "gan_adv_noise" in args.regularization:
            mi.logger.debug("regularization_strength for GAN_noise is {}".format(args.regularization_strength))
            mi.pre_GAN_train(30)
            noise_aware = args.noise_aware #set to False to bypass the noise-aware training, set to True is default.
            if noise_aware:
                mi.logger.debug("== Noise-Aware MIA attack (smart attack to break GAN_noise Defense) ==")
        elif "local_dp" in args.regularization:
            noise_aware = args.noise_aware #set to False to bypass the noise-aware training, set to True is default.
            if noise_aware:
                mi.logger.debug("== Noise-Aware MIA attack (smart attack to break Local Differential Privacy) ==")
        # [REMOVED] dropout / topkprune branches (defences removed from MIA_torch.py)
        else:
            noise_aware = False

        # [REMOVED] commented-out code for generating a new set of target images

        '''Use a fix set of testing image for each experiment'''
        if args.dataset == "cifar10":
            images = torch.load("./test_cifar10_image.pt")
            labels = torch.load("./test_cifar10_label.pt")
        elif args.dataset == "svhn":
            images = torch.load("./test_svhn_image.pt")
            labels = torch.load("./test_svhn_label.pt")
        elif args.dataset == "cifar100":
            images = torch.load("./test_cifar100_image.pt")
            labels = torch.load("./test_cifar100_label.pt")
        elif args.dataset == "mnist":
            images = torch.load("./test_mnist_image.pt")
            labels = torch.load("./test_mnist_label.pt")
        elif args.dataset == "fmnist":
            images = torch.load("./test_fmnist_image.pt")
            labels = torch.load("./test_fmnist_label.pt")
        elif args.dataset == "facescrub":
            images = torch.load("./test_facescrub_image.pt")
            labels = torch.load("./test_facescrub_label.pt")

        for client_id in range(mi.num_client):
            mi.save_image_act_pair(images, labels, client_id, args.num_epochs, attack_from_later_layer= args.attack_from_later_layer, attack_option= args.attack_scheme)


        log_frequency = 500
        skip_valid = False
        if not skip_valid:
            LOG = mi(verbose=True, progress_bar=True, log_frequency=log_frequency)

        # [REMOVED] commented-out mi.train_GAN()

        # [ADDED] loop over the decoders (L0-L3); results per decoder
        summary = {}
        for ae_type in decoder_list:
            mi.gan_AE_type = ae_type  # MIA_attack builds its decoder from this attribute
            mse_score_list = []
            ssim_score_list = []
            psnr_score_list = []

            for random_seed in random_seed_list:
                torch.manual_seed(random_seed)
                np.random.seed(random_seed)
                client_mse_list = []
                client_ssim_list = []
                client_psnr_list = []
                for j in collude_list:  # [CHANGED] was: all clients except the target
                    mse_score, ssim_score, psnr_score = mi.MIA_attack(args.attack_epochs, attack_option=args.attack_scheme, collude_client=j, target_client=target_client, noise_aware = noise_aware, loss_type = args.attack_loss_type, attack_from_later_layer = args.attack_from_later_layer, MIA_optimizer=args.MIA_optimizer, MIA_lr=args.MIA_lr)
                    client_mse_list.append(mse_score)
                    client_ssim_list.append(ssim_score)
                    client_psnr_list.append(psnr_score)

                    # [ADDED] keep the results of this decoder/seed: rename the attack folder
                    attack_dir = os.path.join(mi.save_dir, "{}_attack_{}to{}".format(args.attack_scheme, j, target_client))
                    kept_dir = "{}_{}_seed{}".format(attack_dir, ae_type, random_seed)
                    if os.path.isdir(attack_dir):
                        if os.path.isdir(kept_dir):
                            rmtree(kept_dir)
                        os.rename(attack_dir, kept_dir)

                mse_score_list.append(np.min(np.array(client_mse_list)))
                ssim_score_list.append(np.max(np.array(client_ssim_list)))
                psnr_score_list.append(np.max(np.array(client_psnr_list)))

            avg_mse_score = np.mean(np.array(mse_score_list))
            avg_ssim_score = np.mean(np.array(ssim_score_list))
            avg_psnr_score = np.mean(np.array(psnr_score_list))
            std_mse_score = np.std(np.array(mse_score_list))
            std_ssim_score = np.std(np.array(ssim_score_list))
            std_psnr_score = np.std(np.array(psnr_score_list))
            summary[ae_type] = (avg_mse_score, avg_ssim_score, avg_psnr_score)
            mi.logger.debug("== {} Training-based {} performance Score with optimizer {}, lr {}, loss type {} on {} epoch saved model ==".format(ae_type, args.attack_scheme, args.MIA_optimizer, args.MIA_lr, args.attack_loss_type, args.num_epochs))

            if not args.attack_confidence_score:
                mi.logger.debug("Reverse Intermediate activation at layer {} (-1 is the smashed-data)".format(args.attack_from_later_layer))
            else:
                mi.logger.debug("Reverse Confidence Score, conventional MIA!")

            mi.logger.debug("MIA performance Score is (MSE, SSIM, PSNR) averaging {} times\n{}, {}, {}\n{}, {}, {}".format(len(random_seed_list), avg_mse_score, avg_ssim_score, avg_psnr_score, std_mse_score, std_ssim_score, std_psnr_score))

        # [ADDED] summary over decoders; "best" = lowest MSE, as in the paper
        mi.logger.debug("== Summary over decoders (MSE, SSIM, PSNR) ==")
        for ae_type, (m, s, p) in summary.items():
            mi.logger.debug("{} ({}): {:.4f}, {:.4f}, {:.2f}".format(DECODERS.get(ae_type, ae_type), ae_type, m, s, p))
        best_ae = min(summary, key=lambda k: summary[k][0])
        mi.logger.debug("Best decoder: {} ({}) with MSE {:.4f}".format(DECODERS.get(best_ae, best_ae), best_ae, summary[best_ae][0]))