# import tensorflow as tf
import numpy as np
from torchvision.transforms.transforms import CenterCrop
import tqdm
import torch.nn.functional as F
# import sklearn
import matplotlib.pyplot as plt
import torch
# import tensorflow_datasets as tfds
import torchvision
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import TensorDataset, sampler, DataLoader
from torchvision.datasets.utils import download_and_extract_archive
import urllib
import tarfile
import os
from functools import lru_cache

BUFFER_SIZE = 10000
SIZE = 32

CINIC10_DIR = './data/cinic10'

# getImagesDS = lambda X, n: np.concatenate([x[0].numpy()[None,] for x in X.take(n)])
CIFAR10_TRAIN_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_TRAIN_STD = (0.247, 0.243, 0.261)
CIFAR100_TRAIN_MEAN = (0.5070751592371323, 0.48654887331495095, 0.4409178433670343)
CIFAR100_TRAIN_STD = (0.2673342858792401, 0.2564384629170883, 0.27615047132568404)
TINYIMAGENET_TRAIN_MEAN = (0.5141, 0.5775, 0.3985)
TINYIMAGENET_TRAIN_STD = (0.2927, 0.2570, 0.1434)


def getImagesDS(X, n):
    image_list = []
    for i in range(n):
        image_list.append(X[i][0].numpy()[None,])
    return np.concatenate(image_list)

class DatasetSplit(torch.utils.data.Dataset):
    def __init__(self, dataset, idxs):
        self.dataset = dataset
        self.idxs = list(idxs)

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        images, labels = self.dataset[self.idxs[item]]
        return images, labels

def remove_class_loader(some_dataset, label_class, batch_size=16, num_workers=2):
    def remove_one_label(target, label):
        label_indices = []
        excluded_indices = []
        for i in range(len(target)):
            if target[i] != label:
                label_indices.append(i)
            else:
                excluded_indices.append(i)
        return label_indices, excluded_indices



    indices, excluded_indices = remove_one_label(some_dataset.targets, label_class)

    new_data_loader = DataLoader(
        some_dataset, shuffle=False, num_workers=num_workers, batch_size=batch_size, sampler = torch.utils.data.sampler.SubsetRandomSampler(indices))
    excluded_data_loader = DataLoader(
        some_dataset, shuffle=False, num_workers=num_workers, batch_size=batch_size, sampler = torch.utils.data.sampler.SubsetRandomSampler(excluded_indices))
    
    return new_data_loader, excluded_data_loader


def noniid_unlabel(dataset, num_users, label_rate, noniid_ratio = 0.2, num_class = 10):
    num_class_per_client = int(noniid_ratio * num_class)
    num_shards, num_imgs = num_class_per_client * num_users, int(len(dataset)/num_users/num_class_per_client)
    idx_shard = [i for i in range(num_shards)]
    dict_users_unlabeled = {i: np.array([], dtype='int64') for i in range(num_users)}
    idxs = np.arange(len(dataset))
    labels = np.arange(len(dataset))  
    

    for i in range(len(dataset)):
        labels[i] = dataset[i][1]
        
    num_items = int(len(dataset)/num_users)
    dict_users_labeled = set()

    # sort labels
    idxs_labels = np.vstack((idxs, labels))
    idxs_labels = idxs_labels[:,idxs_labels[1,:].argsort()]#索引值
    idxs = idxs_labels[0,:]

    # divide and assign
    for i in range(num_users):
        rand_set = set(np.random.choice(idx_shard, num_class_per_client, replace=False))
        idx_shard = list(set(idx_shard) - rand_set)
        for rand in rand_set:
            dict_users_unlabeled[i] = np.concatenate((dict_users_unlabeled[i], idxs[rand*num_imgs:(rand+1)*num_imgs]), axis=0)

    dict_users_labeled = set(np.random.choice(list(idxs), int(len(idxs) * label_rate), replace=False))
    
    for i in range(num_users):

        dict_users_unlabeled[i] = set(dict_users_unlabeled[i])
#         dict_users_labeled = dict_users_labeled | set(np.random.choice(list(dict_users_unlabeled[i]), int(num_items * label_rate), replace=False))
        dict_users_unlabeled[i] = dict_users_unlabeled[i] - dict_users_labeled


    return dict_users_labeled, dict_users_unlabeled

def noniid_alllabel(dataset, num_users, noniid_ratio = 0.2, num_class = 10):
    num_class_per_client = int(noniid_ratio * num_class)
    num_shards, num_imgs = num_class_per_client * num_users, int(len(dataset)/num_users/num_class_per_client)
    idx_shard = [i for i in range(num_shards)]
    dict_users_labeled = {i: np.array([], dtype='int64') for i in range(num_users)}
    idxs = np.arange(len(dataset))
    labels = np.arange(len(dataset))  
    

    for i in range(len(dataset)):
        labels[i] = dataset[i][1]
        
    num_items = int(len(dataset)/num_users)

    # sort labels
    idxs_labels = np.vstack((idxs, labels))
    idxs_labels = idxs_labels[:,idxs_labels[1,:].argsort()]#索引值
    idxs = idxs_labels[0,:]

    # divide and assign
    for i in range(num_users):
        rand_set = set(np.random.choice(idx_shard, num_class_per_client, replace=False))
        idx_shard = list(set(idx_shard) - rand_set)
        for rand in rand_set:
            dict_users_labeled[i] = np.concatenate((dict_users_labeled[i], idxs[rand*num_imgs:(rand+1)*num_imgs]), axis=0)
    
    for i in range(num_users):

        dict_users_labeled[i] = set(dict_users_labeled[i])


    return dict_users_labeled

def get_cifar10_trainloader(batch_size=16, num_workers=2, shuffle=True, num_client = 1, collude_use_public = False, data_portion = 1.0, noniid_ratio = 1.0):
    """ return training dataloader
    Args:
        mean: mean of cifar10 training dataset
        std: std of cifar10 training dataset
        path: path to cifar10 training python dataset
        batch_size: dataloader batchsize
        num_workers: dataloader num_works
        shuffle: whether to shuffle
    Returns: train_data_loader:torch dataloader object
    """

    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_TRAIN_MEAN, CIFAR10_TRAIN_STD)
    ])
    #cifar00_training = CIFAR10Train(path, transform=transform_train)
    cifar10_training = torchvision.datasets.CIFAR10(root='./data/cifar10', train=True, download=True, transform=transform_train)

    indices = torch.randperm(len(cifar10_training))[:int(len(cifar10_training)* data_portion)]

    cifar10_training = torch.utils.data.Subset(cifar10_training, indices)

    if num_client == 1:
        cifar10_training_loader = [DataLoader(
            cifar10_training, shuffle=shuffle, num_workers=num_workers, batch_size=batch_size)]
    elif num_client > 1:
        cifar10_training_loader = []

        if noniid_ratio < 1.0:
            cifar10_training_subset_list = noniid_alllabel(cifar10_training, num_client, noniid_ratio, 100)

        if not collude_use_public:
            for i in range(num_client):
                if noniid_ratio == 1.0:
                    cifar10_training_subset = torch.utils.data.Subset(cifar10_training, list(range(i * (len(cifar10_training)//num_client), (i+1) * (len(cifar10_training)//num_client))))
                else:
                    cifar10_training_subset = DatasetSplit(cifar10_training, cifar10_training_subset_list[i])
                
                subset_training_loader = DataLoader(
                    cifar10_training_subset, shuffle=shuffle, num_workers=num_workers, batch_size=batch_size)
                cifar10_training_loader.append(subset_training_loader)
        else:
            '''1 + collude + (n-2) vanilla clients, all training data is shared by n-1 clients'''
            # cifar10_test = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_train)
            # subset_training_loader = DataLoader(
            #     cifar10_test, shuffle=shuffle, num_workers=num_workers, batch_size=batch_size)
            # cifar10_training_loader.append(subset_training_loader)
            # for i in range(num_client-1):
            #     cifar10_training_subset = torch.utils.data.Subset(cifar10_training, list(range(i * (len(cifar10_training)//(num_client-1)), (i+1) * (len(cifar10_training)//(num_client-1)))))
            #     subset_training_loader = DataLoader(
            #         cifar10_training_subset, shuffle=shuffle, num_workers=num_workers, batch_size=batch_size)
            #     cifar10_training_loader.append(subset_training_loader)
            # # switch the testloader to collude position
            # temp = cifar10_training_loader[0]
            # cifar10_training_loader[0] = cifar10_training_loader[1]
            # cifar10_training_loader[1] = temp

            '''1+ (n-1) * collude, the single client gets all training data'''
            subset_training_loader = DataLoader(
                cifar10_training, shuffle=shuffle, num_workers=num_workers, batch_size=batch_size)
            cifar10_training_loader.append(subset_training_loader)
            cifar10_test = torchvision.datasets.CIFAR10(root='./data/cifar10', train=False, download=True, transform=transform_train)
            for i in range(num_client-1):
                subset_training_loader = DataLoader(
                    cifar10_test, shuffle=shuffle, num_workers=num_workers, batch_size=batch_size)
                
                cifar10_training_loader.append(subset_training_loader)
    cifar10_training2 = torchvision.datasets.CIFAR10(root='./data/cifar10', train=True, download=True, transform=transform_train)

    cifar10_training_mem = torch.utils.data.Subset(cifar10_training2, list(range(0, 5000)))
    xmem_training_loader = DataLoader(
        cifar10_training_mem, shuffle=shuffle, num_workers=num_workers, batch_size=batch_size)

    cifar10_testing_mem = torch.utils.data.Subset(cifar10_training2, list(range(5000, 10000)))
    xmem_testing_loader = DataLoader(
        cifar10_testing_mem, shuffle=shuffle, num_workers=num_workers, batch_size=batch_size)


    return cifar10_training_loader, xmem_training_loader, xmem_testing_loader

def get_cifar10_testloader(batch_size=16, num_workers=2, shuffle=True, extra_cls_removed_dataset = False, cls_to_remove = 0):
    """ return training dataloader
    Args:
        mean: mean of cifar10 test dataset
        std: std of cifar10 test dataset
        path: path to cifar10 test python dataset
        batch_size: dataloader batchsize
        num_workers: dataloader num_works
        shuffle: whether to shuffle
    Returns: cifar10_test_loader:torch dataloader object
    """
    transform_train = transforms.Compose([
        #transforms.ToPILImage(),
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_TRAIN_MEAN, CIFAR10_TRAIN_STD)
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_TRAIN_MEAN, CIFAR10_TRAIN_STD)
    ])

    transform_exlabel = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    cifar10_test = torchvision.datasets.CIFAR10(root='./data/cifar10', train=False, download=True, transform=transform_test)
    cifar10_test_loader = DataLoader(
        cifar10_test, shuffle=shuffle, num_workers=num_workers, batch_size=batch_size)
    
    cifar10_test2 = torchvision.datasets.CIFAR10(root='./data/cifar10', train=False, download=True, transform=transform_train)
    cifar10_training_nomem = torch.utils.data.Subset(cifar10_test2, list(range(0, len(cifar10_test2)//2)))
    nomem_training_loader = DataLoader(
        cifar10_training_nomem, shuffle=shuffle, num_workers=num_workers, batch_size=batch_size)

    cifar10_testing_nomem = torch.utils.data.Subset(cifar10_test2, list(range(len(cifar10_test2)//2, len(cifar10_test2))))
    nomem_testing_loader = DataLoader(
        cifar10_testing_nomem, shuffle=shuffle, num_workers=num_workers, batch_size=batch_size)


    if extra_cls_removed_dataset:

        cifar10_training = torchvision.datasets.CIFAR10(root='./data/cifar10', train=True, download=True, transform=transform_exlabel)
        cifar10_cls_rm_loader, cifar10_cls_ex_loader = remove_class_loader(cifar10_training, cls_to_remove, batch_size, num_workers)
        return cifar10_test_loader, cifar10_cls_rm_loader, cifar10_cls_ex_loader
    return cifar10_test_loader, nomem_training_loader, nomem_testing_loader




def get_cifar100_trainloader(batch_size=16, num_workers=2, shuffle=True, num_client = 1, collude_use_public = False, data_portion = 1.0, noniid_ratio = 1.0):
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
    
    cifar100_training = torchvision.datasets.CIFAR100(root='./data/cifar100', train=True, download=True, transform=transform_train)
    
    indices = torch.randperm(len(cifar100_training))[:int(len(cifar100_training)* data_portion)]

    cifar100_training = torch.utils.data.Subset(cifar100_training, indices)
    
    if num_client == 1:
        cifar100_training_loader = [DataLoader(
            cifar100_training, shuffle=shuffle, num_workers=num_workers, batch_size=batch_size)]
    
    elif num_client > 1:
        cifar100_training_loader = []

        if noniid_ratio < 1.0:
            cifar100_training_subset_list = noniid_alllabel(cifar100_training, num_client, noniid_ratio, 100)
        

        if not collude_use_public:
            for i in range(num_client):
                if noniid_ratio == 1.0:
                    cifar100_training_subset = torch.utils.data.Subset(cifar100_training, list(range(i * (len(cifar100_training)//num_client), (i+1) * (len(cifar100_training)//num_client))))
                else:
                    cifar100_training_subset = DatasetSplit(cifar100_training, cifar100_training_subset_list[i])
                
                subset_training_loader = DataLoader(
                    cifar100_training_subset, shuffle=shuffle, num_workers=num_workers, batch_size=batch_size)
                cifar100_training_loader.append(subset_training_loader)
        else:
            '''1 + collude + (n-2) vanilla clients, all training data is shared by n-1 clients'''
            # cifar100_test = torchvision.datasets.CIFAR100(root='./data', train=False, download=True, transform=transform_train)
            # subset_training_loader = DataLoader(
            #     cifar100_test, shuffle=shuffle, num_workers=num_workers, batch_size=batch_size)
            # cifar100_training_loader.append(subset_training_loader)
            # for i in range(num_client-1):
            #     cifar100_training_subset = torch.utils.data.Subset(cifar100_training, list(range(i * (len(cifar100_training)//(num_client-1)), (i+1) * (len(cifar100_training)//(num_client-1)))))
            #     subset_training_loader = DataLoader(
            #         cifar100_training_subset, shuffle=shuffle, num_workers=num_workers, batch_size=batch_size)
            #     cifar100_training_loader.append(subset_training_loader)
            # # switch the testloader to collude position
            # temp = cifar100_training_loader[0]
            # cifar100_training_loader[0] = cifar100_training_loader[1]
            # cifar100_training_loader[1] = temp

            '''1+ (n-1) * collude, the single client gets all training data'''
            subset_training_loader = DataLoader(
                cifar100_training, shuffle=shuffle, num_workers=num_workers, batch_size=batch_size)
            cifar100_training_loader.append(subset_training_loader)
            cifar100_test = torchvision.datasets.CIFAR100(root='./data/cifar100', train=False, download=True, transform=transform_train)
            for i in range(num_client-1):
                subset_training_loader = DataLoader(
                    cifar100_test, shuffle=shuffle, num_workers=num_workers, batch_size=batch_size)
                
                cifar100_training_loader.append(subset_training_loader)

    cifar100_training2 = torchvision.datasets.CIFAR100(root='./data/cifar100', train=True, download=True, transform=transform_train)

    cifar100_training_mem = torch.utils.data.Subset(cifar100_training2, list(range(0, 5000)))
    xmem_training_loader = DataLoader(
        cifar100_training_mem, shuffle=shuffle, num_workers=num_workers, batch_size=batch_size)

    cifar100_testing_mem = torch.utils.data.Subset(cifar100_training2, list(range(5000, 10000)))
    xmem_testing_loader = DataLoader(
        cifar100_testing_mem, shuffle=shuffle, num_workers=num_workers, batch_size=batch_size)


    return cifar100_training_loader, xmem_training_loader, xmem_testing_loader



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
    transform_train = transforms.Compose([
        #transforms.ToPILImage(),
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_TRAIN_MEAN, CIFAR100_TRAIN_STD)
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_TRAIN_MEAN, CIFAR100_TRAIN_STD)
    ])

    transform_exlabel = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    #cifar100_test = CIFAR100Test(path, transform=transform_test)
    cifar100_test = torchvision.datasets.CIFAR100(root='./data/cifar100', train=False, download=True, transform=transform_test)
    cifar100_test_loader = DataLoader(
        cifar100_test, shuffle=shuffle, num_workers=num_workers, batch_size=batch_size)

    cifar100_test2 = torchvision.datasets.CIFAR100(root='./data/cifar100', train=False, download=True, transform=transform_train)
    cifar100_training_nomem = torch.utils.data.Subset(cifar100_test2, list(range(0, len(cifar100_test2)//2)))
    nomem_training_loader = DataLoader(
        cifar100_training_nomem, shuffle=shuffle, num_workers=num_workers, batch_size=batch_size)

    cifar100_testing_nomem = torch.utils.data.Subset(cifar100_test2, list(range(len(cifar100_test2)//2, len(cifar100_test2))))
    nomem_testing_loader = DataLoader(
        cifar100_testing_nomem, shuffle=shuffle, num_workers=num_workers, batch_size=batch_size)
    if extra_cls_removed_dataset:
        cifar100_training = torchvision.datasets.CIFAR100(root='./data/cifar100', train=True, download=True, transform=transform_exlabel)
        cifar100_cls_rm_loader, cifar100_cls_ex_loader = remove_class_loader(cifar100_training, cls_to_remove, batch_size, num_workers)
        return cifar100_test_loader, cifar100_cls_rm_loader, cifar100_cls_ex_loader
    return cifar100_test_loader, nomem_training_loader, nomem_testing_loader

def _is_cinic10_imagenet_file(path):
    return path.endswith('.png') and not os.path.basename(path).startswith('cifar10-')


def _cinic10_no_cifar(split, transform):
    """CINIC-10 split ('train', 'valid' or 'test') without the CIFAR-10 images.
    ImageFolder sorts the class folders alphabetically -> same label order as CIFAR-10."""
    root = os.path.join(CINIC10_DIR, split)  # [CHANGED] read only the requested split (was: all three splits mixed, classes = test/train/valid)
    if not os.path.isdir(root):
        download_and_extract_archive(
                    "https://datashare.ed.ac.uk/bitstream/handle/10283/3192/CINIC-10.tar.gz",
                    download_root=CINIC10_DIR  # [CHANGED] archive holds train/ valid/ test/ -> extract into the parent folder
                    )
    return datasets.ImageFolder(root, transform=transform, is_valid_file=_is_cinic10_imagenet_file)


def compute_mean_std(dataset, cache_file=None, batch_size=500, num_workers=2):

    if cache_file is not None and os.path.isfile(cache_file):
        return torch.load(cache_file)
    s1 = torch.zeros(3, dtype=torch.float64)
    s2 = torch.zeros(3, dtype=torch.float64)
    n = 0
    for x, _ in DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers):
        x = x.double()
        s1 += x.sum(dim=(0, 2, 3))
        s2 += (x ** 2).sum(dim=(0, 2, 3))
        n += x.shape[0] * x.shape[2] * x.shape[3]
    mean = s1 / n
    std = (s2 / n - mean ** 2).sqrt()
    stats = (tuple(mean.tolist()), tuple(std.tolist()))
    if cache_file is not None:
        torch.save(stats, cache_file)
    return stats


@lru_cache(maxsize=None)
def get_stl10_unlabeled_stats():
    cache_file = './data/stl10_unlabeled_32_stats.pt'
    if os.path.isfile(cache_file):
        return torch.load(cache_file)
    tf = transforms.Compose([
        transforms.Resize((32, 32), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor()
    ])
    ds = torchvision.datasets.STL10(root='./data/stl10', split='unlabeled', download=True, transform=tf)
    return compute_mean_std(ds, cache_file=cache_file)


@lru_cache(maxsize=None)
def get_cinic10_no_cifar_stats():
    cache_file = './data/cinic10_no_cifar_train_stats.pt'
    if os.path.isfile(cache_file):
        return torch.load(cache_file)
    ds = _cinic10_no_cifar('train', transforms.ToTensor())
    return compute_mean_std(ds, cache_file=cache_file)

def _fixed_subset_indices(n_total, data_portion=1.0, num_images=None, subset_seed=0):  # [ADDED]
    """[ADDED] indices of a fixed random subset: own generator, so the subset does not change with the
    global (attack) seed; num_images (exact count) takes precedence over data_portion."""
    g = torch.Generator().manual_seed(subset_seed)
    n = num_images if num_images is not None else int(n_total * data_portion)
    return torch.randperm(n_total, generator=g)[:min(n, n_total)]


def get_stl10_unlabeled_loader(batch_size=16, num_workers=2, shuffle=True, data_portion=1.0, mean=None, std=None,
                               num_images=None, subset_seed=0):  # [CHANGED] added num_images, subset_seed
    """ return dataloader over the STL-10 unlabeled split (100k images), resized 96x96 -> 32x32
    Args:
        batch_size: dataloader batchsize
        num_workers: dataloader num_works
        shuffle: whether to shuffle
        data_portion: fraction of the 100k images to use
        mean, std: normalization (default None: STL-10 unlabeled stats at 32x32, see get_stl10_unlabeled_stats)
    Returns: stl10_unlabeled_loader: torch dataloader object (labels are all -1)
    """
    if mean is None or std is None:
        mean, std = get_stl10_unlabeled_stats()

    transform_train = transforms.Compose([
        transforms.Resize((32, 32), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    stl10_unlabeled = torchvision.datasets.STL10(root='./data/stl10', split='unlabeled', download=True, transform=transform_train)

    indices = _fixed_subset_indices(len(stl10_unlabeled), data_portion, num_images, subset_seed)  # [CHANGED] fixed subset

    stl10_unlabeled = torch.utils.data.Subset(stl10_unlabeled, indices)

    stl10_unlabeled_loader = DataLoader(
        stl10_unlabeled, shuffle=shuffle, num_workers=num_workers, batch_size=batch_size)

    return stl10_unlabeled_loader


def get_cinic10_trainloader(batch_size=16, num_workers=2, shuffle=True, num_client=1, data_portion=1.0, mean=None, std=None):
    """ return training dataloaders for the ImageNet part of CINIC-10 train 
    Args:
        batch_size: dataloader batchsize
        num_workers: dataloader num_works
        shuffle: whether to shuffle
        num_client: number of IID clients (contiguous split of the shuffled subset)
        data_portion: fraction of the 70k images to use
        mean, std: normalization (default None: CINIC-10 train stats without CIFAR images, see get_cinic10_no_cifar_stats)
    Returns: cinic10_training_loader: list of torch dataloader objects (one per client)
    """
    if mean is None or std is None:
        mean, std = get_cinic10_no_cifar_stats()

    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    cinic10_training = _cinic10_no_cifar('train', transform_train)

    indices = torch.randperm(len(cinic10_training))[:int(len(cinic10_training) * data_portion)]

    cinic10_training = torch.utils.data.Subset(cinic10_training, indices)

    if num_client == 1:
        cinic10_training_loader = [DataLoader(
            cinic10_training, shuffle=shuffle, num_workers=num_workers, batch_size=batch_size)]
    elif num_client > 1:
        cinic10_training_loader = []
        for i in range(num_client):
            cinic10_training_subset = torch.utils.data.Subset(cinic10_training, list(range(i * (len(cinic10_training)//num_client), (i+1) * (len(cinic10_training)//num_client))))
            subset_training_loader = DataLoader(
                cinic10_training_subset, shuffle=shuffle, num_workers=num_workers, batch_size=batch_size)
            cinic10_training_loader.append(subset_training_loader)

    return cinic10_training_loader


def get_cinic10_testloader(batch_size=16, num_workers=2, shuffle=True, mean=None, std=None, data_portion=1.0,
                           num_images=None, subset_seed=0): 
    """ return test dataloader for the ImageNet part of CINIC-10 test (70k images, CIFAR-10 images removed)
    Args:
        batch_size: dataloader batchsize
        num_workers: dataloader num_works
        shuffle: whether to shuffle
        mean, std: normalization (default None: CINIC-10 train stats without CIFAR images, see get_cinic10_no_cifar_stats)
    Returns: cinic10_test_loader: torch dataloader object
    """
    if mean is None or std is None:
        mean, std = get_cinic10_no_cifar_stats()

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    cinic10_test = _cinic10_no_cifar('test', transform_test)
    indices = _fixed_subset_indices(len(cinic10_test), data_portion, num_images, subset_seed)  # [CHANGED] fixed subset
    cinic10_test = torch.utils.data.Subset(cinic10_test, indices)
    
    cinic10_test_loader = DataLoader(
        cinic10_test, shuffle=shuffle, num_workers=num_workers, batch_size=batch_size)

    return cinic10_test_loader