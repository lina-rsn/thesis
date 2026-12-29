##################################################################################
# FID between the target data and auxiliary datasets (RQ1b)
# all sets: N = 10000 images, [0, 1], 32x32, no augmentation, fixed sampling seed
# N = 10000 chosen to be able to compute fid between cifar train and test (standard assumption in the lit.)
# reference point: client 0 vs client 1 (same distribution, disjoint images)
# STL-10 (96x96) is downsampled to 32x32 so that all sets share the CIFAR resolution; only unlabeled set used 
# STL 10: labeled & unlabeled data come from different distributions; there are too few labeled images (< 10 000)
# run with:  python measure_aux_fid.py   
##################################################################################
import os
import csv
import argparse
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import Subset, DataLoader
from torchmetrics.image.fid import FrechetInceptionDistance
from torchvision.datasets.utils import download_and_extract_archive

parser = argparse.ArgumentParser(description='FID between client data and auxiliary datasets')
parser.add_argument('--n', default=10000, type=int, help='images per set (same for all sets)')  # to be able to compare the basis scenario of using the test set
parser.add_argument('--sample_seed', default=123, type=int, help='seed for drawing N images from larger sets')
parser.add_argument('--split_seed', default=123, type=int, help='same as split_seed in datasets_torch.py')
parser.add_argument('--num_client', default=5, type=int, help='same as training')
parser.add_argument('--batch_size', default=100, type=int)
parser.add_argument('--out', default="aux_fid.csv", type=str)


def sample(ds, n, seed):
    if len(ds) < n:
        raise ValueError("set has only {} images, need {}".format(len(ds), n))
    idx = torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed))[:n].tolist()
    return Subset(ds, idx)


if __name__ == "__main__":
    args = parser.parse_args()

    tf = transforms.ToTensor() 

    tf_stl = transforms.Compose([ # resizing to 32x32
        transforms.Resize((32, 32), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
    ])

    c10_train = torchvision.datasets.CIFAR10(root='./data/cifar10', train=True, download=True, transform=tf)

    # client split to be able to compare client 1 to client 0 for a baseline
    perm = torch.randperm(len(c10_train), generator=torch.Generator().manual_seed(args.split_seed))
    per_client = len(perm) // args.num_client
    client = lambda c: Subset(c10_train, perm[c * per_client:(c + 1) * per_client].tolist())
    reference = sample(client(0), args.n, args.sample_seed)  # the victim's data
    
    candidates = {
        "client1 (same distribution; floor)": sample(client(1), args.n, args.sample_seed),
        "cifar10_test":   sample(torchvision.datasets.CIFAR10(root='./data/cifar10', train=False, download=True, transform=tf), args.n, args.sample_seed),
        "cifar100_test": sample(torchvision.datasets.CIFAR100(root='./data/cifar100', train=False, download=True, transform=tf), args.n, args.sample_seed),
        "stl10_unlabeled_32": sample(torchvision.datasets.STL10(root='./data/stl10', split="unlabeled", download=True, transform=tf_stl), args.n, args.sample_seed),
    }

    # load cinic from archive
    cinic_dir = "./data/cinic10/"
    if not os.path.isdir(os.path.join(cinic_dir, "train")):
        download_and_extract_archive(
            "https://datashare.ed.ac.uk/bitstream/handle/10283/3192/CINIC-10.tar.gz",
            download_root=cinic_dir
            )
    cinic = torchvision.datasets.ImageFolder(  # dropping the CIFAR-10 images contained in CINIC
        os.path.join(cinic_dir, "test"), transform=tf,
        is_valid_file=lambda p: p.endswith(".png") and not os.path.basename(p).startswith("cifar10-"))
    candidates["cinic10_imagenet"] = sample(cinic, args.n, args.sample_seed)

    fid = FrechetInceptionDistance(feature=2048, normalize=True, reset_real_features=False)  # CPU (not supported on MPS)
    for x, _ in DataLoader(reference, batch_size=args.batch_size, num_workers=0):
        fid.update(x, real=True)

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)  # quotes names that contain commas
        w.writerow(["aux_set", "n", "fid"])
        for name, ds in candidates.items():
            fid.reset()  # keeps the reference features (reset_real_features=False)
            for x, _ in DataLoader(ds, batch_size=args.batch_size, num_workers=0):
                fid.update(x, real=False)
            score = fid.compute().item()
            print("FID(client0, {}) = {:.2f}  (N = {})".format(name, score, args.n))
            w.writerow([name, args.n, "{:.4f}".format(score)])