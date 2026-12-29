##################################################################################
#
# generates a fixed target set for the attack ONCE; all runs (seeds, conditions) use these files
# saved as <name>_image.pt (normalized images, N x 3 x 32 x 32) and
#   <name>_label.pt (labels, N), plus <name>_indices.pt 
#   and <name>.png (visual check)
#   --source train : the first n training images of --client under the fixed split (split_seed)
#                    -> targets/train_cifar10_client0_n10000_*
#   --source test  : n random test images (literature setting, e.g. for baseline B)
#                    -> targets/test_cifar10_n10000_*
# run with:  python make_target_set.py
#            python make_target_set.py --source test
# requires the split_seed change in datasets_torch.py (torch.randperm with its own generator);
# --split_seed, --num_client and --dataset_portion match the training runs
##################################################################################

import os
import argparse

import torch
import torchvision
import torchvision.transforms as transforms
from torchvision.utils import save_image

from datasets_torch import CIFAR10_TRAIN_MEAN, CIFAR10_TRAIN_STD, CIFAR100_TRAIN_MEAN, CIFAR100_TRAIN_STD

parser = argparse.ArgumentParser(description='Fixed target set for the MIA (ResSFL file convention)')
parser.add_argument('--dataset', default="cifar10", type=str, choices=["cifar10", "cifar100"])
parser.add_argument('--source', default="train", type=str, choices=["train", "test"],
                    help='train = training images of --client, test = random test images')
parser.add_argument('--n', default=10000, type=int, help='number of target images')
parser.add_argument('--split_seed', default=123, type=int,
                    help='same as split_seed in datasets_torch.py (train); seed of the random draw (test)')
parser.add_argument('--num_client', default=5, type=int,
                    help='number of users of the split = num_client / client_sample_ratio (same as training)')
parser.add_argument('--dataset_portion', default=1.0, type=float, help='same as training')
parser.add_argument('--client', default=0, type=int, help='target client (only for --source train)')
parser.add_argument('--out_dir', default="targets", type=str, help='folder for the target set files')


if __name__ == "__main__":
    args = parser.parse_args()

    if args.dataset == "cifar10":
        mean, std, DS = CIFAR10_TRAIN_MEAN, CIFAR10_TRAIN_STD, torchvision.datasets.CIFAR10
    else:
        mean, std, DS = CIFAR100_TRAIN_MEAN, CIFAR100_TRAIN_STD, torchvision.datasets.CIFAR100
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])  # clean, no augmentation
    base = DS(root='./data', train=(args.source == "train"), download=True, transform=tf)
    g = torch.Generator().manual_seed(args.split_seed)

    if args.source == "train":
        if not 0 <= args.client < args.num_client:
            parser.error("--client must be in [0, {}]".format(args.num_client - 1))
        # IID split exactly as in get_<dataset>_trainloader
        perm = torch.randperm(len(base), generator=g)[:int(len(base) * args.dataset_portion)]
        per_client = len(perm) // args.num_client
        client_idx = perm[args.client * per_client:(args.client + 1) * per_client]
        if args.n > len(client_idx):
            parser.error("client {} has only {} images".format(args.client, len(client_idx)))
        selected = client_idx[:args.n].tolist()  # client order comes from randperm -> random sample
        name = "train_{}_client{}_n{}".format(args.dataset, args.client, args.n)
    else:
        if args.n > len(base):
            parser.error("the test set has only {} images".format(len(base)))
        selected = torch.randperm(len(base), generator=g)[:args.n].tolist()
        name = "test_{}_n{}".format(args.dataset, args.n)

    images = torch.stack([base[i][0] for i in selected])   # normalized, N x 3 x 32 x 32 (as test_cifar10_image.pt)
    labels = torch.tensor([base[i][1] for i in selected])  # N (as test_cifar10_label.pt)

    os.makedirs(args.out_dir, exist_ok=True)
    prefix = os.path.join(args.out_dir, name)
    if os.path.isfile(prefix + "_image.pt"):
        raise FileExistsError("{}_image.pt exists - delete it on purpose if you really want a new target set".format(prefix))
    torch.save(images, prefix + "_image.pt")
    torch.save(labels, prefix + "_label.pt")
    torch.save(torch.tensor(selected), prefix + "_indices.pt")  

    # visual check: images in [0, 1]
    m, s = torch.tensor(mean).view(1, 3, 1, 1), torch.tensor(std).view(1, 3, 1, 1)
    save_image((images * s + m).clamp(0, 1), prefix + ".png", nrow=16)

    print("saved {} {} images -> {}_image.pt / _label.pt / _indices.pt / .png".format(
        len(selected), args.source, prefix))
    print("label counts: {}".format(torch.bincount(labels).tolist()))