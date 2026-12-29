import numpy as np
import os
# REMOVED: import scipy.sparse as sp  (unused; dropped to avoid an extra dependency)
import torch
from torchvision.utils import save_image
from PIL import Image
import numpy as np
import torch.nn.functional as F
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.data import SubsetRandomSampler
import torchvision.transforms as transforms
import torch
import torchvision
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader
import os


CIFAR100_TRAIN_MEAN = (0.5070751592371323, 0.48654887331495095, 0.4409178433670343)
CIFAR100_TRAIN_STD = (0.2673342858792401, 0.2564384629170883, 0.27615047132568404)

# ADDED: CIFAR-10 normalisation constants (also used by denormalize below)
CIFAR10_TRAIN_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_TRAIN_STD = (0.2470, 0.2435, 0.2616)

class DatasetSplit(torch.utils.data.Dataset):
    def __init__(self, dataset, idxs):
        self.dataset = dataset
        self.idxs = list(idxs)

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        images, labels = self.dataset[self.idxs[item]]
        return images, labels

class ImageTensor(torch.utils.data.Dataset):
    # MODIFIED: added `root` so that the image/activation pairs of the attack are written to and read
    # from the run directory instead of the hard-coded ./tmp and ./attack_<id> folders
    def __init__(self, pairs, type, target_client=1, transform=None, limited_num = None, root='.'):
        self.transform = transform
        self.to_tensor = transforms.ToTensor()
        self.to_pil = transforms.ToPILImage()
        self.pairs = pairs
        self.trans_type = type
        self.target_client = target_client
        self.root = root  # ADDED

    def load_tensor(self, tensor, type):
        if type == 'h':
            if len(tensor.size()) == 4:
                tensor = tensor.view(tensor.size()[1:])
            tensor.requires_grad = False
        if type == 'img':
            if self.to_tensor(tensor).shape[0] == 4:
                tensor = self.to_tensor(tensor)[:3, :, :]
                tensor = self.to_pil(tensor)
        if type == 'label':
            if len(tensor.size()) == 4:
                tensor = tensor.view(tensor.size()[1:])
            tensor.requires_grad = False
        return tensor

    def __getitem__(self, index):
        if self.trans_type == 'train':
            h = self.pairs[index]
            h = self.load_tensor(h, 'h')
            # MODIFIED: root-relative path, .png (lossless) instead of .jpg
            img = Image.open(os.path.join(self.root, 'tmp', str(index) + '.png'))
            img = self.load_tensor(img, 'img')
            img = self.transform(img)
            return img, h
        else:
            h, label = self.pairs[index]
            h = self.load_tensor(h, 'h')
            label = self.load_tensor(label, 'label')
            # MODIFIED: root-relative path, .png (lossless) instead of .jpg
            img = Image.open(os.path.join(self.root, 'attack_' + str(self.target_client), str(index) + '.png'))
            img = self.load_tensor(img, 'img')
            img = self.transform(img)
            return img, h, label

    def __len__(self):
        return len(self.pairs)

# MODIFIED: added target_client and root. FIXED: target_client was not passed on before, so
# ImageTensor always read ./attack_1/ regardless of which client was attacked.
def apply_transform_test(batch_size, pairs, shuffle_seed = 123, dataset = None, target_client = 0, root = '.'):
    """
    """
    std = [1.0, 1.0, 1.0]
    mean = [0.0, 0.0, 0.0]

    trainTransform = transforms.Compose([transforms.ToTensor(),
                                         transforms.Normalize(mean, std)
                                         ])
    dataset = ImageTensor(transform=trainTransform, pairs=pairs, type='test',
                          target_client=target_client, root=root)

    testloader = torch.utils.data.DataLoader(dataset,
                                             batch_size=batch_size,
                                             shuffle=False, num_workers=0)
    return testloader


# MODIFIED: added root
def apply_transform(batch_size, pairs, shuffle_seed = 123, dataset = None, root = '.'):
    """
    """
    std = [1.0, 1.0, 1.0]
    mean = [0.0, 0.0, 0.0]

    train_split = 0.9
    trainTransform = transforms.Compose([transforms.ToTensor(),
                                         transforms.Normalize(mean, std)
                                         ])
    dataset = ImageTensor(transform=trainTransform, pairs=pairs, type = 'train', root=root)
    dataset_size = len(dataset)
    indices = list(range(dataset_size))
    split = int(np.floor(train_split * dataset_size))
    np.random.seed(shuffle_seed)
    np.random.shuffle(indices)
    train_indices, test_indices = indices[:split], indices[split:]
    train_sampler = SubsetRandomSampler(train_indices)
    test_sampler = SubsetRandomSampler(test_indices)

    trainloader = torch.utils.data.DataLoader(dataset,
                                              batch_size=batch_size,
                                              shuffle=False, num_workers=0,
                                              sampler=train_sampler, drop_last=True)

    testloader = torch.utils.data.DataLoader(dataset,
                                             batch_size=batch_size,
                                             shuffle=False, num_workers=0,
                                             sampler=test_sampler, drop_last=True)
    return trainloader, testloader


# ADDED: shared helper so CIFAR-10 and CIFAR-100 use the same client split logic
def _split_trainset(training_set, batch_size, num_workers, shuffle, num_client, data_portion, noniid_ratio,
                    return_indices):
    indices = torch.randperm(len(training_set))[:int(len(training_set)* data_portion)]

    training_subset = torch.utils.data.Subset(training_set, indices)

    client_indices = []  # ADDED: original dataset indices held by each client (needed to pick attack victims)
    if num_client == 1:
        training_loader = [DataLoader(
            training_subset, shuffle=shuffle, num_workers=num_workers, batch_size=batch_size)]
        client_indices.append(indices.tolist())

    elif num_client > 1:
        training_loader = []

        for i in range(num_client):
            if noniid_ratio == 1.0:
                part = list(range(i * (len(training_subset)//num_client), (i+1) * (len(training_subset)//num_client)))
                client_subset = torch.utils.data.Subset(training_subset, part)
                client_indices.append(indices[part].tolist())  # ADDED
            else:
                # ADDED: the original code crashed here (undefined variable); make it explicit
                raise NotImplementedError("non-IID splits are not implemented in this repo")

            subset_training_loader = DataLoader(
                client_subset, shuffle=shuffle, num_workers=num_workers, batch_size=batch_size, drop_last=True)
            training_loader.append(subset_training_loader)

    if return_indices:  # ADDED
        return training_loader, client_indices
    return training_loader


def get_cifar100_trainloader(batch_size=16, num_workers=2, shuffle=True, num_client = 1, collude_use_public = False, data_portion = 1.0, noniid_ratio = 1.0,
                             return_indices = False):  # ADDED: return_indices
    """ return training dataloader
    Args:
        mean: mean of cifar100 training dataset
        std: std of cifar100 training dataset
        path: path to cifar100 training python dataset
        batch_size: dataloader batchsize
        num_workers: dataloader num_works
        shuffle: whether to shuffle
    Returns: train_data_loader:torch dataloader object
    """

    transform_train = transforms.Compose([
        #transforms.ToPILImage(),
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_TRAIN_MEAN, CIFAR100_TRAIN_STD)
    ])

    cifar100_training = torchvision.datasets.CIFAR100(root='./data', train=True, download=True, transform=transform_train)
    # MODIFIED: client splitting moved into _split_trainset (same logic, shared with CIFAR-10)
    return _split_trainset(cifar100_training, batch_size, num_workers, shuffle, num_client, data_portion,
                           noniid_ratio, return_indices)

def get_cifar100_testloader(batch_size=16, num_workers=2, shuffle=True, extra_cls_removed_dataset = False, cls_to_remove = 0):
    """ return training dataloader
    Args:
        mean: mean of cifar100 test dataset
        std: std of cifar100 test dataset
        path: path to cifar100 test python dataset
        batch_size: dataloader batchsize
        num_workers: dataloader num_works
        shuffle: whether to shuffle
    Returns: cifar100_test_loader:torch dataloader object
    """
    # REMOVED: unused transform_train definition

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_TRAIN_MEAN, CIFAR100_TRAIN_STD)
    ])

    cifar100_test = torchvision.datasets.CIFAR100(root='./data', train=False, download=True, transform=transform_test)
    # MODIFIED: drop_last=False, so accuracy is computed on all 10,000 test images (drop_last was only
    # needed for the hard-coded batch size of 128 in the removed D3SFL modules)
    cifar100_test_loader = DataLoader(
        cifar100_test, shuffle=False, num_workers=num_workers, batch_size=batch_size, drop_last=False)

    return cifar100_test_loader


# ADDED: CIFAR-10 train loader (same augmentation and client split as CIFAR-100)
def get_cifar10_trainloader(batch_size=16, num_workers=2, shuffle=True, num_client = 1, data_portion = 1.0, noniid_ratio = 1.0,
                            return_indices = False):
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_TRAIN_MEAN, CIFAR10_TRAIN_STD)
    ])
    cifar10_training = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
    return _split_trainset(cifar10_training, batch_size, num_workers, shuffle, num_client, data_portion,
                           noniid_ratio, return_indices)


# ADDED: CIFAR-10 test loader
def get_cifar10_testloader(batch_size=16, num_workers=2):
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_TRAIN_MEAN, CIFAR10_TRAIN_STD)
    ])
    cifar10_test = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
    return DataLoader(cifar10_test, shuffle=False, num_workers=num_workers, batch_size=batch_size, drop_last=False)


# ADDED: loader over a client's *training* images without augmentation. These are the attack victims:
# the server received smashed data of exactly these images during training.
def get_victim_loader(dataset, indices, batch_size=128, num_workers=2):
    if dataset == 'cifar10':
        mean, std, cls = CIFAR10_TRAIN_MEAN, CIFAR10_TRAIN_STD, torchvision.datasets.CIFAR10
    elif dataset == 'cifar100':
        mean, std, cls = CIFAR100_TRAIN_MEAN, CIFAR100_TRAIN_STD, torchvision.datasets.CIFAR100
    else:
        raise ValueError(dataset)
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    train_set = cls(root='./data', train=True, download=True, transform=transform)
    return DataLoader(torch.utils.data.Subset(train_set, indices), shuffle=False,
                      num_workers=num_workers, batch_size=batch_size)


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(output, target, topk=(1,)):
    """Computes the precision@k for the specified values of k"""
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()

    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].view(-1).float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res


class WarmUpLR(_LRScheduler):
    """warmup_training learning rate scheduler
    Args:
        optimizer: optimzier(e.g. SGD)
        total_iters: totoal_iters of warmup phase
    """
    def __init__(self, optimizer, total_iters, last_epoch=-1):

        self.total_iters = total_iters
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        """we will use the first m batches, and set the learning
        rate to base_lr * m / total_iters
        """
        return [base_lr * self.last_epoch / (self.total_iters + 1e-8) for base_lr in self.base_lrs]

# MODIFIED: added `root`; images saved as .png under <root>/tmp
def gen_ir(val_single_loader, client, device, dataset, root='.'):
    """
    Generate (Raw Input - Intermediate Representation) Pair for Training of the AutoEncoder
    """

    client.encoder.eval()
    file_id = 0
    pairs = []
    os.makedirs(os.path.join(root, 'tmp'), exist_ok=True)  # MODIFIED: moved out of the loop, root-relative
    for i, (input, target) in enumerate(val_single_loader):
        input = input.to(device)

        # compute output
        with torch.no_grad():
            ir = client.train_encode_forward(input)  # MODIFIED: train_encode_forward now returns one tensor

        ir = ir.float()

        input = denormalize(input, dataset)

        for i in range(input.size(0)):  # FIXED: was range(128), which breaks on a smaller last batch
            inp_img_path = os.path.join(root, 'tmp', "{}.png".format(file_id))  # MODIFIED: .png, root

            save_image(input[None, i, :, :, :], inp_img_path)
            pairs.append(ir[None, i, :, :].cpu())  # MODIFIED: keep activations on CPU (memory)
            file_id += 1
    print("Overall size of Training/Validation Datset for AE is {}: {}".format(int(file_id * 0.9),
                                                                                int(file_id * 0.1)))
    return pairs

def denormalize(x, dataset): # normalize a zero mean, std = 1 to range [0, 1]

    if dataset == "cifar10":
        # MODIFIED: use the same constants as the CIFAR-10 loaders (was std [0.247, 0.243, 0.261])
        std = CIFAR10_TRAIN_STD
        mean = CIFAR10_TRAIN_MEAN
    elif dataset == "cifar100":
        std = [0.2673342858792401, 0.2564384629170883, 0.27615047132568404]
        mean = [0.5070751592371323, 0.48654887331495095, 0.4409178433670343]
    elif dataset == "facescrub":
        std = (0.2058, 0.2275, 0.2098)
        mean = (0.5708, 0.5905, 0.4272)
    # 3, H, W, B
    tensor = x.clone().permute(1, 2, 3, 0)
    for t, m, s in zip(range(tensor.size(0)), mean, std):
        tensor[t] = (tensor[t]).mul_(s).add_(m)
    # B, 3, H, W
    return torch.clamp(tensor, 0, 1).permute(3, 0, 1, 2)


# ADDED: SSIM (Gaussian window 11, sigma 1.5) for images in [0,1]; returns one value per image
def ssim(x, y, window_size=11, sigma=1.5):
    channels = x.size(1)
    coords = torch.arange(window_size, dtype=x.dtype, device=x.device) - window_size // 2
    g = torch.exp(-coords ** 2 / (2 * sigma ** 2))
    g = (g / g.sum()).unsqueeze(0)
    window = (g.t() @ g).expand(channels, 1, window_size, window_size).contiguous()
    pad = window_size // 2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_x = F.conv2d(x, window, padding=pad, groups=channels)
    mu_y = F.conv2d(y, window, padding=pad, groups=channels)
    sigma_x = F.conv2d(x * x, window, padding=pad, groups=channels) - mu_x ** 2
    sigma_y = F.conv2d(y * y, window, padding=pad, groups=channels) - mu_y ** 2
    sigma_xy = F.conv2d(x * y, window, padding=pad, groups=channels) - mu_x * mu_y
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / \
               ((mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2))
    return ssim_map.flatten(1).mean(1)


# ADDED: PSNR for images in [0,1]; returns one value per image
def psnr(x, y):
    mse = ((x - y) ** 2).flatten(1).mean(1)
    return 10 * torch.log10(1.0 / mse.clamp_min(1e-10))
