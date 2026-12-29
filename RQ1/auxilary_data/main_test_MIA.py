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
#      own target set:  --target_images my_imgs.pt --target_labels my_labels.pt
##################################################################################
#
# CHANGES FROM THE ORIGINAL SCRIPT:
# defaults match main_MIA.py: CifarResNet18, cut 2, 5 clients, V1_epoch, saves/baseline
# --filename optional: same automatic run name as main_MIA.py
# --test_best off by default (attacks epoch --num_epochs); --test_best attacks the best checkpoint  # [CHANGED] comment matched to the code
# --gan_AE_type all (default) runs L0, L1, L2, L3 one after the other
# --collude_client: 1 by default, -1 = every non-target client (original behaviour)
# only the arguments the modified MIA_torch.MIA / MIA_attack accept are passed
#   (regularization, bottleneck, noise_aware, bhtsne, confidence-score, GAN-defence
#   options removed - they made the constructor / MIA_attack raise a TypeError)
# removed --attack_from_later_layer (its forward hooks are commented out in MIA_torch.py,
#   so it silently fell back to the smashed data) and the PSNR attack loss (crashes in
#   MIA_torch.attack, whose validation criterion is None for PSNR)
# --dataset = client's (training) dataset, cifar10 / cifar100  # [CHANGED]
# --aux_dataset = attacker's auxiliary data (RQ1b): cifar10 / cifar100 / cinic10 / stl10, default = --dataset  # [ADDED]
#   results of different aux sets go to separate folders / TensorBoard runs and get their own CSV column  # [ADDED]
# checkpoint accuracy is logged explicitly instead of via mi(), which logged it as
#   "Best Average Validation Accuracy"
# target activations are generated only for the target client (the attack uses no other)
# attack seeds start at --random_seed (original: always 123), so folder names match the run
# scores are AVERAGED over the colluding clients (original: best client per metric), then mean/std over seeds
# --target_images / --target_labels: use your own fixed target set
# LOGGING:
#   - every attack (decoder x seed x colluding client) gets its own folder
#     <attack>_<decoder>_seed<seed>/ that holds images, model.pt AND its attack.log;
#     the attack logger's handlers are closed after each attack (no duplicated lines)
#   - every attack gets its own TensorBoard run: tensorboard/<attack>_<decoder>_seed<seed>
#   - MIA.log gets a marked block per attack run: settings, checkpoint accuracy,
#     score per attack, mean/std per decoder, summary table, best decoder
#   - every attack is appended as one row to <folder>/attack_results.csv
##################################################################################

import os
import csv
import logging
import argparse
from datetime import datetime
from shutil import rmtree, move

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

import MIA_torch

# the four inversion models of the paper (L0, L1, L2, L3)
DECODERS = {"conv_normN0C16": "L0", "res_normN0C16": "L1", "res_normN2C32": "L2", "res_normN4C64": "L3"}

CSV_FIELDS = ["timestamp", "run", "checkpoint", "test_acc", "attack_scheme", "aux_dataset", "decoder", "decoder_label",  # [CHANGED] added aux_dataset
              "seed", "collude_client", "target_client", "attack_epochs", "optimizer", "lr", "loss_type",
              "mse", "ssim", "psnr", "fid"]   

parser = argparse.ArgumentParser(description='Model inversion attack for the ResSFL replication')

# must match the training setting (main_MIA.py)
parser.add_argument('--arch', default="CifarResNet18", type=str, choices=["CifarResNet18", "resnet20", "resnet32"],
                    help='model architecture (same as training)')
parser.add_argument('--cutlayer', default=2, type=int, help='number of layers in local (same as training)')
parser.add_argument('--batch_size', default=128, type=int, help='training batch size (same as training)')
parser.add_argument('--filename', default=None, type=str,
                    help='name of the save folder of the trained run (default: built from the settings)')
parser.add_argument('--folder', default="saves/baseline", type=str, help='parent folder of the save folder')
parser.add_argument('--num_client', default=5, type=int, help='number of clients (same as training)')
parser.add_argument('--dataset', default="cifar10", type=str, choices=["cifar10", "cifar100"],  
                    help="client's dataset (same as training)")
parser.add_argument('--aux_dataset', default="stl10", type=str, choices=["cifar10", "cifar100", "cinic10", "stl10"], 
                    help="attacker's auxiliary dataset (RQ1b); default: same as --dataset")
parser.add_argument('--random_seed', default=127, type=int,
                    help='random seed of the training run (run name) and first attack seed')
parser.add_argument('--scheme', default="V1_epoch", type=str, choices=["V1_epoch", "V1_batch"],
                    help='SFL scheme (same as training)')

# which checkpoint to attack
parser.add_argument('--test_best', action=argparse.BooleanOptionalAction, default=False,
                    help='attack the best checkpoint (--no-test_best: attack epoch --num_epochs)')
parser.add_argument('--num_epochs', default=200, type=int,
                    help='epoch of the checkpoint to attack (only used with --no-test_best)')

# attack setting
parser.add_argument('--target_client', default=0, type=int, help='id of the target client')
parser.add_argument('--collude_client', default=1, type=int,
                    help='id of the colluding client; -1 = every non-target client (original behaviour)')
parser.add_argument('--attack_scheme', default="MIA", type=str, choices=["MIA"],  # [CHANGED] MIA_mf removed: not implemented in MIA_torch.MIA_attack
                    help='MIA = decoder-based attack')
parser.add_argument('--attack_epochs', default=50, type=int, help='number of epochs for the MIA attack algorithm')
parser.add_argument('--gan_AE_type', default="all", type=str, choices=["all"] + list(DECODERS.keys()) + ["custom"],
                    help='attacker decoder: all (= L0, L1, L2, L3) or one decoder name (ignored for MIA_mf)')
parser.add_argument('--attack_loss_type', default="MSE", type=str, choices=["MSE", "SSIM"],
                    help='loss used to train the attacker decoder')
parser.add_argument('--MIA_optimizer', default="Adam", type=str, choices=["Adam", "SGD"],
                    help='optimizer used to train the attacker decoder')
parser.add_argument('--MIA_lr', default=1e-3, type=float, help='learning rate used in attack')
parser.add_argument('--average_time', default=1, type=int,
                    help='number of attack repetitions (seeds random_seed .. random_seed+N-1)')
parser.add_argument('--target_images', default="/Users/anhelinarusyn/Desktop/thesis/baseline/targets/train_cifar10_client0_n10000_image.pt", type=str,
                    help='fixed target images (.pt), ResSFL set: ./test_cifar10_image.pt')
parser.add_argument('--target_labels', default="/Users/anhelinarusyn/Desktop/thesis/baseline/targets/train_cifar10_client0_n10000_label.pt", type=str,
                    help='labels of the target images (.pt), ResSFL set: ./test_cifar10_label.pt')
parser.add_argument('--results_csv', default=None, type=str,
                    help='CSV file the results are appended to (default: <folder>/attack_results.csv)')
parser.add_argument('--measure_option', action='store_true', default=False,
                    help='if True, log MACs / params of the models and decoders')


def close_logger(name):
    """Close and detach all handlers of a logger, so the next setup_logger call with the same
    name starts clean (otherwise every call adds a handler and lines get duplicated)."""
    lg = logging.getLogger(name)
    for h in list(lg.handlers):
        h.close()
        lg.removeHandler(h)


def append_csv(path, row):
    new_file = not os.path.isfile(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    args = parser.parse_args()

    if args.filename is None:
            args.filename = "{}_cut{}_{}_{}c_{}_seed{}".format(args.arch, args.cutlayer, args.scheme, args.num_client,
                                                             args.dataset, args.random_seed)
    checkpoint = "best" if args.test_best else args.num_epochs
    save_dir_name = "./{}/{}".format(args.folder, args.filename)
    baseline_dir = "/Users/anhelinarusyn/Desktop/thesis/baseline/{}/{}".format(args.folder, args.filename)
    first_ckpt = os.path.join(baseline_dir, "checkpoint_f_{}.tar".format(checkpoint))
    if not os.path.isfile(first_ckpt):
        raise FileNotFoundError("No checkpoint {} - train with main_MIA.py using the same settings first".format(first_ckpt))

    if not 0 <= args.target_client < args.num_client:
        parser.error("--target_client must be in [0, {}]".format(args.num_client - 1))
    if args.collude_client >= 0:
        if args.collude_client >= args.num_client:
            parser.error("--collude_client must be -1 or in [0, {}]".format(args.num_client - 1))
        collude_list = [args.collude_client]
    elif args.num_client > 1:
        collude_list = [j for j in range(args.num_client) if j != args.target_client]
    else:
        collude_list = [0]

    if args.attack_scheme == "MIA":
        decoder_list = list(DECODERS.keys()) if args.gan_AE_type == "all" else [args.gan_AE_type]
    else:
        decoder_list = ["mf"]  # model-free attack has no decoder; label only used for folder / log names
    seed_list = list(range(args.random_seed, args.random_seed + args.average_time))

    results_csv = args.results_csv or os.path.join(args.folder, "attack_results.csv")
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    torch.manual_seed(args.random_seed)
    np.random.seed(args.random_seed)

    # ---------------- model ----------------
    print("Attacking {} (checkpoint: {})".format(save_dir_name, checkpoint))
    mi = MIA_torch.MIA(args.arch, args.cutlayer, args.batch_size, n_epochs=checkpoint, scheme=args.scheme,
                       num_client=args.num_client, dataset=args.dataset, save_dir=save_dir_name,
                       gan_AE_type=decoder_list[0] if args.attack_scheme == "MIA" else "custom",
                       random_seed=args.random_seed, measure_option=args.measure_option)
    mi.aux_dataset = args.aux_dataset  # [ADDED] attacker's data; mi.dataset stays the client's data

    mi.logger.debug("=" * 70)
    mi.logger.debug("ATTACK RUN {} on checkpoint '{}'".format(timestamp, checkpoint))
    mi.logger.debug("Settings: {}".format(vars(args)))
    mi.logger.debug("Decoders: {} | seeds: {} | colluding clients: {} | target client: {} | aux data: {}".format(  # [CHANGED] + aux
        [DECODERS.get(d, d) for d in decoder_list], seed_list, collude_list, args.target_client, args.aux_dataset))

    if args.measure_option:
        if hasattr(mi.model, "get_MAC_param"):
            c_mac, c_num_param, s_mac, s_num_param = mi.model.get_MAC_param()
            mi.logger.debug("Client Model's Mac and Param are {} and {}".format(c_mac, c_num_param))
            mi.logger.debug("Server Model's Mac and Param are {} and {}".format(s_mac, s_num_param))
        else:
            mi.logger.debug("measure_option: {} has no get_MAC_param, skipped".format(args.arch))

    mi.resume(first_ckpt)

    # sanity check of the loaded checkpoint (in V1 all clients are identical after averaging)
    mi.logger.debug("Smashed-data size: {}".format(tuple(mi.model.get_smashed_data_size())))
    test_acc, test_loss = mi.validate_target(client_id=args.target_client)
    mi.logger.debug("Loaded checkpoint '{}':".format(first_ckpt))
    mi.logger.debug("Loaded checkpoint '{}': test accuracy {:.2f}% (loss {:.4f}) on client {}".format(
        checkpoint, test_acc, test_loss, args.target_client))

    # ---------------- fixed target set ----------------
    img_path = args.target_images or "./test_{}_image.pt".format(args.dataset)
    lbl_path = args.target_labels or "./test_{}_label.pt".format(args.dataset)
    for p in (img_path, lbl_path):
        if not os.path.isfile(p):
            raise FileNotFoundError("Target set file {} not found".format(p))
    images = torch.load(img_path)
    labels = torch.load(lbl_path)
    mi.logger.debug("Target set: {} images from {}".format(images.size(0), img_path))

    # (image, smashed data, label) of the target client -> save_activation_client_<t>_epoch_<checkpoint>/
    mi.save_image_act_pair(images, labels, args.target_client, checkpoint, attack_option=args.attack_scheme)

    # ---------------- attacks ----------------
    summary = {}
    for ae_type in decoder_list:
        label = DECODERS.get(ae_type, ae_type)
        if args.attack_scheme == "MIA":
            mi.gan_AE_type = ae_type  # MIA_attack builds its decoder from this attribute

        seed_scores = []
        for seed in seed_list:
            torch.manual_seed(seed)
            np.random.seed(seed)
            client_scores = []
            for j in collude_list:
                attack_name = "{}_attack_{}to{}".format(args.attack_scheme, j, args.target_client)
                attack_dir = os.path.join(mi.save_dir, attack_name)
                attack_log = os.path.join(mi.save_dir, "{}_attack_{}_{}.log".format(args.attack_scheme, j,
                                                                                   args.target_client))
                logger_name = "{}_{}to{}_attack_logger".format(str(mi.save_dir), j, args.target_client)
                run_tag = "{}_aux-{}_seed{}".format(ae_type, args.aux_dataset, seed)  
                kept_dir = "{}_{}".format(attack_dir, run_tag)  

                # start from a clean state (left-overs of an earlier / crashed run)
                for d in (attack_dir, kept_dir):
                    if os.path.isdir(d):
                        rmtree(d)
                if os.path.isfile(attack_log):
                    os.remove(attack_log)

                # own TensorBoard run per attack, so decoder curves do not overlap
                default_writer = mi.writer
                mi.writer = SummaryWriter(log_dir=os.path.join(mi.save_dir, "tensorboard",
                                                               "{}_{}".format(attack_name, run_tag)))  # [CHANGED] + aux
                mi.logger.debug("-- {} ({}), aux {}, seed {}, client {} -> {}: attack started".format(  # [CHANGED] + aux
                    label, ae_type, args.aux_dataset, seed, j, args.target_client))
                try:
                    mse, ssim, psnr, fid = mi.MIA_attack(args.attack_epochs, attack_option=args.attack_scheme,
                                                    collude_client=j, target_client=args.target_client,
                                                    loss_type=args.attack_loss_type,
                                                    MIA_optimizer=args.MIA_optimizer, MIA_lr=args.MIA_lr)
                finally:
                    mi.writer.close()
                    mi.writer = default_writer
                    close_logger(logger_name)

                # keep images, model.pt and the attack log together
                if os.path.isdir(attack_dir):
                    os.rename(attack_dir, kept_dir)
                    if os.path.isfile(attack_log):
                        move(attack_log, os.path.join(kept_dir, "attack.log"))

                mi.logger.debug("-- {} ({}), aux {}, seed {}, client {} -> {}: MSE {:.4f}  SSIM {:.4f}  PSNR {:.2f}  FID {:.2f}".format(  # [CHANGED] + aux
                    label, ae_type, args.aux_dataset, seed, j, args.target_client, mse, ssim, psnr, fid))
                append_csv(results_csv, {
                    "timestamp": timestamp, "run": args.filename, "checkpoint": checkpoint,
                    "test_acc": round(test_acc, 3), "attack_scheme": args.attack_scheme,
                    "aux_dataset": args.aux_dataset,  
                    "decoder": ae_type, "decoder_label": label, "seed": seed,
                    "collude_client": j, "target_client": args.target_client,
                    "attack_epochs": args.attack_epochs, "optimizer": args.MIA_optimizer, "lr": args.MIA_lr,
                    "loss_type": args.attack_loss_type,
                    "mse": round(float(mse), 6), "ssim": round(float(ssim), 6), "psnr": round(float(psnr), 4), "fid": round(float(fid), 4)})
                client_scores.append((mse, ssim, psnr, fid)) 

            cs = np.array(client_scores, dtype=float)
            seed_scores.append(cs.mean(axis=0))

        ss = np.array(seed_scores, dtype=float)
        mean, std = ss.mean(axis=0), ss.std(axis=0)
        summary[ae_type] = (mean, std)
        mi.logger.debug("== {} ({}): {} attack, aux {}, optimizer {}, lr {}, loss {}, {} epochs, checkpoint '{}' ==".format(  # [CHANGED] + aux
            label, ae_type, args.attack_scheme, args.aux_dataset, args.MIA_optimizer, args.MIA_lr, args.attack_loss_type,
            args.attack_epochs, checkpoint))
        mi.logger.debug("   mean over {} colluding client(s) x {} seed(s): MSE {:.4f}  SSIM {:.4f}  PSNR {:.2f}  FID {:.2f}".format(
            len(collude_list), len(seed_list), *mean))
        mi.logger.debug("   std over the {} seed(s) (0 with one seed):  MSE {:.4f}  SSIM {:.4f}  PSNR {:.2f}  FID {:.2f}".format(
            len(seed_list), *std))

    # ---------------- summary ----------------
    mi.logger.debug("== Summary (attack on cut-layer {} smashed data, checkpoint '{}', test acc {:.2f}%, aux data {}) ==".format(  # [CHANGED] + aux
        args.cutlayer, checkpoint, test_acc, args.aux_dataset))
    mi.logger.debug("   decoder                      MSE      SSIM     PSNR     FID")
    for ae_type, (mean, std) in summary.items():
        mi.logger.debug("   {:<4} {:<18}  {:.4f}   {:.4f}   {:.2f}   {:.2f}".format(
            DECODERS.get(ae_type, ae_type), ae_type, *mean))
    if len(summary) > 1:
        best_ae = min(summary, key=lambda k: summary[k][0][0])  # lowest MSE = strongest attack
        mi.logger.debug("Best decoder: {} ({}) with MSE {:.4f}".format(
            DECODERS.get(best_ae, best_ae), best_ae, summary[best_ae][0][0]))
    mi.logger.debug("Results appended to {}".format(os.path.abspath(results_csv)))
    mi.logger.debug("=" * 70)
