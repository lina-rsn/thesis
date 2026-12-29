##################################################################################
#
# helper functions for the replication of the ResSFL paper
# (logging, metrics, FedAvg, LR warm-up, distance correlation, attack datasets)
# based on https://github.com/zlijingtao/ResSFL/blob/main/utils.py
# used by MIA_torch.py
##################################################################################
#
# CHANGES FROM THE ORIGINAL SCRIPT:
# removed all functions/classes not used by MIA_torch.py, main_MIA.py, main_test_MIA.py:
#   piecewise_clustering, clustering_loss, dropout_defense, prune_defense, spurious_loss
#   (and the commented-out spurious_*_V0), zeroing_grad, save_grad, load_grad, torch_diff,
#   plot_change, optimizer_to, scheduler_to, MMD_loss, clip, deprocess, summary,
#   summary_string, CustomPad, GaussianSmoothing, commented-out __main__ test
# removed the imports only those functions needed (OrderedDict, math, numbers,
#   torch.nn.functional, matplotlib)
# moved all remaining imports to the top of the file
# DistanceCorrelationLoss._distance_matrix: matrix is created on the device of the data
#   (was always CPU -> device mismatch on GPU/MPS)
##################################################################################

import logging
import sys
import copy
from glob import glob

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.data import SubsetRandomSampler

formatter = logging.Formatter('%(asctime)s %(levelname)s %(message)s')


# [REMOVED] piecewise_clustering, clustering_loss (unused weight-clustering regularizer)

def freeze_model_bn(model):
    for module in model.modules():
        # print(module)
        if isinstance(module, nn.BatchNorm2d):
            if hasattr(module, 'weight'):
                module.weight.requires_grad_(False)
            if hasattr(module, 'bias'):
                module.bias.requires_grad_(False)
            module.eval()


def prune_top_n_percent_left(tensor, n = 20):
    # used by the "truncate" attack option (not the top-k pruning defense)
    tensor_shape = tensor.size()
    num_ele = int(np.prod(tensor_shape) * (100 - n) / 100.)
    tensor = torch.flatten(tensor)
    _, index = tensor.topk(k = num_ele, dim = 0, largest = False)
    tensor[index] = 0.0
    return tensor.view(tensor_shape)


# [REMOVED] dropout_defense, prune_defense (defenses removed from MIA_torch.py)
# [REMOVED] spurious_loss and the commented-out spurious_score_V0 / spurious_loss_V0 (never called)


def average_weights(w):
    """
    Returns the average of the weights.
    """
    w_avg = copy.deepcopy(w[0].state_dict())
    for key in w_avg.keys():
        for i in range(1, len(w)):
            w_avg[key] += w[i].state_dict()[key]
        w_avg[key] = torch.true_divide(w_avg[key], len(w))
    return w_avg


# [REMOVED] zeroing_grad, save_grad, load_grad, torch_diff, plot_change (unused)

def setup_logger(name, log_file, level=logging.INFO, console_out = True):
    """To setup as many loggers as you want"""

    handler = logging.FileHandler(log_file, mode='a')
    handler.setFormatter(formatter)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    while logger.hasHandlers():
        logger.removeHandler(logger.handlers[0])
    logger.addHandler(handler)
    if console_out:
        stdout_handler = logging.StreamHandler(sys.stdout)
        logger.addHandler(stdout_handler)
    return logger


def accuracy(output, target, topk=(1,), compress_V4shadowlabel = False, num_client = 10):
    """Computes the precision@k for the specified values of k"""
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    if compress_V4shadowlabel:
        pred = pred % num_client
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].view(-1).float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res


def get_PSNR(refimg, invimg, peak = 1.0):
    psnr = 10*torch.log10(peak**2 / torch.mean((refimg - invimg)**2))
    return psnr


# [REMOVED] optimizer_to, scheduler_to, MMD_loss (unused)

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


def pairwise_dist_torch(A):
    sigma = torch.Tensor([1e-7]).to(A.device)
    r = torch.sum(A*A, axis = 1)
    r = r.view(-1, 1)
    # print(r)
    D = torch.maximum(r - 2*torch.matmul(A, A.t()) + r.t(), sigma)
    D = torch.sqrt(D)
    return D


class DistanceCorrelationLoss(torch.nn.modules.loss._Loss):
    # NoPeek variant selected with "ttitcombe" in the regularization option
    def forward(self, input_data, intermediate_data):
        input_data = input_data.view(input_data.size(0), -1)
        intermediate_data = intermediate_data.view(intermediate_data.size(0), -1)

        # Get A matrices of data
        A_input = self._A_matrix(input_data)
        A_intermediate = self._A_matrix(intermediate_data)

        # Get distance variances
        input_dvar = self._distance_variance(A_input)
        intermediate_dvar = self._distance_variance(A_intermediate)

        # Get distance covariance
        dcov = self._distance_covariance(A_input, A_intermediate)

        # Put it together
        dcorr = dcov / (input_dvar * intermediate_dvar).sqrt()

        return dcorr

    def _distance_covariance(self, a_matrix, b_matrix):
        return (a_matrix * b_matrix).sum().sqrt() / a_matrix.size(0)

    def _distance_variance(self, a_matrix):
        return (a_matrix ** 2).sum().sqrt() / a_matrix.size(0)

    def _A_matrix(self, data):
        distance_matrix = self._distance_matrix(data)

        row_mean = distance_matrix.mean(dim=0, keepdim=True)
        col_mean = distance_matrix.mean(dim=1, keepdim=True)
        data_mean = distance_matrix.mean()

        return distance_matrix - row_mean - col_mean + data_mean

    def _distance_matrix(self, data):
        n = data.size(0)
        # [CHANGED] create the matrix on the same device/dtype as the data (original: always CPU)
        distance_matrix = torch.zeros((n, n), device=data.device, dtype=data.dtype)

        for i in range(n):
            for j in range(n):
                row_diff = data[i] - data[j]
                distance_matrix[i, j] = (row_diff ** 2).sum()

        return distance_matrix


def dist_corr_torch(X, Y):
    n = float(X.size()[0])
    sigma = torch.Tensor([1e-7]).to(X.device)
    a = pairwise_dist_torch(X)
    b = pairwise_dist_torch(Y)
    # print(a, b)
    A = a - torch.mean(a, axis=1) - torch.unsqueeze(torch.mean(a, axis=0), axis=1) + torch.mean(a)
    B = b - torch.mean(b, axis=1) - torch.unsqueeze(torch.mean(b, axis=0), axis=1) + torch.mean(b)
    # print(A,B)
    dCovXY = torch.sqrt(sigma + torch.sum(A*B) / (n ** 2)) # Add sigma to avoid nan loss
    dVarXX = torch.sqrt(sigma + torch.sum(A*A) / (n ** 2))
    dVarYY = torch.sqrt(sigma + torch.sum(B*B) / (n ** 2))
    dCorXY = dCovXY / (torch.sqrt(sigma + dVarXX * dVarYY) + sigma)  # Add sigma to avoid nan loss
    return dCorXY


def dist_corr(img, act):
    # default NoPeek distance-correlation loss
    flattened_input = img.view(img.size(0), -1)
    flattened_act = act.view(act.size(0), -1)
    return dist_corr_torch(flattened_input, flattened_act)


# [REMOVED] clip, deprocess (unused; datasets_torch.py uses torch.clip, not this function)

def _tensor_size(t):
    return t.size()[1]*t.size()[2]*t.size()[3]


def l2loss(x):
    # used by the optimisation-based attack (MIA_mf)
    return (x**2).mean()


def TV(x):
    # total variation, used by the optimisation-based attack (MIA_mf)
    batch_size = x.size()[0]
    h_x = x.size()[2]
    w_x = x.size()[3]
    count_h = _tensor_size(x[:,:,1:,:])
    count_w = _tensor_size(x[:,:,:,1:])
    h_tv = torch.pow(x[:,:,1:,:]-x[:,:,:h_x-1,:], 2).sum()
    w_tv = torch.pow(x[:,:,:,1:]-x[:,:,:,:w_x-1], 2).sum()
    return (h_tv / count_h + w_tv / count_w) / batch_size


# [REMOVED] summary, summary_string (model summary printer), CustomPad, GaussianSmoothing (unused)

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


class ImageTensorFolder(torch.utils.data.Dataset):
    # (image, smashed data[, label]) pairs saved by gen_ir / save_image_act_pair

    def __init__(self, img_path, tensor_path, label_path = "None", img_fmt="npy", tns_fmt="npy", lbl_fmt="npy", transform=None, limited_num = None):
        self.img_fmt = img_fmt
        self.tns_fmt = tns_fmt
        self.lbl_fmt = lbl_fmt
        select_idx = None
        if limited_num is not None:
            limited_num_10 = (limited_num// 10) * 10
            select_idx = []
            visited_label = {}
            filepaths = label_path + "/*.{}".format(lbl_fmt)
            files = sorted(glob(filepaths))
            count = 0
            index = 0
            # for index in range(limited_num_10):
            while count < limited_num_10:
                label = self.load_tensor(files[index], file_format=self.lbl_fmt)
                if label.item() not in visited_label:
                    visited_label[label.item()] = 1
                    select_idx.append(index)
                    # print(label.item())
                    count += 1
                elif visited_label[label.item()] < limited_num_10 // 10:
                    visited_label[label.item()] += 1
                    select_idx.append(index)
                    # print(label.item())
                    count += 1
                index += 1
                # print(label.item())
        self.img_paths = self.get_all_files(img_path, file_format=img_fmt, select_idx = select_idx)
        self.tensor_paths = self.get_all_files(tensor_path, file_format=tns_fmt, select_idx = select_idx)
        if label_path != "None":
            self.label_paths = self.get_all_files(label_path, file_format=lbl_fmt, select_idx = select_idx)
        else:
            self.label_paths = None
        self.transform = transform
        self.to_tensor = transforms.ToTensor()
        self.to_pil = transforms.ToPILImage()

    def get_all_files(self, path, file_format="png", select_idx = None):
        filepaths = path + "/*.{}".format(file_format)
        files = sorted(glob(filepaths))
        # print(files[0:10])
        if select_idx is None:
            return files
        else:
            file_list = []
            for i in select_idx:
                file_list.append(files[i])
            return file_list

    def load_img(self, filepath, file_format="png"):
        if file_format in ["png", "jpg", "jpeg"]:
            img = Image.open(filepath)
            # Drop alpha channel
            if self.to_tensor(img).shape[0] == 4:
                img = self.to_tensor(img)[:3, :, :]
                img = self.to_pil(img)
        elif file_format == "npy":
            img = np.load(filepath)
            #cifar10_mean = [0.4914, 0.4822, 0.4466]
            #cifar10_std = [0.247, 0.243, 0.261]
            img = np.uint8(255 * img)
            img = self.to_pil(img)
        elif file_format == "pt":
            img = torch.load(filepath)
        else:
            print("Unknown format")
            exit()
        return img

    def load_tensor(self, filepath, file_format="png"):
        if file_format == "png":
            tensor = Image.open(filepath)
            # Drop alpha channel
            if self.to_tensor(tensor).shape[0] == 4:
                tensor = self.to_tensor(tensor)[:3, :, :]
        elif file_format == "npy":
            tensor = np.load(filepath)
            tensor = self.to_tensor(tensor)
        elif file_format == "pt":
            tensor = torch.load(filepath)
            if len(tensor.size()) == 4:
                tensor = tensor.view(tensor.size()[1:])
            # print(tensor.size())
            tensor.requires_grad = False
        elif file_format == "label":
            tensor = torch.load(filepath)
            if len(tensor.size()) == 4:
                tensor = tensor.view(tensor.size()[1:])
            # print(tensor.size())
            tensor.requires_grad = False
        return tensor

    def __getitem__(self, index):
        img = self.load_img(self.img_paths[index], file_format=self.img_fmt)

        if self.transform is not None:
            img = self.transform(img)

        intermed_rep = self.load_tensor(self.tensor_paths[index], file_format=self.tns_fmt)

        if self.label_paths is not None:
            label = self.load_tensor(self.label_paths[index], file_format=self.lbl_fmt)
            return img, intermed_rep, label
        else:
            return img, intermed_rep

    def __len__(self):
        return len(self.img_paths)


def apply_transform_test(batch_size, image_data_dir, tensor_data_dir, limited_num = None, shuffle_seed = 123, dataset = None):
    """
    Loader for the attack's target set (fixed images + smashed data + labels).
    """
    std = [1.0, 1.0, 1.0]
    mean = [0.0, 0.0, 0.0]
    # if dataset is None:
    #     std = [1.0, 1.0, 1.0]
    #     mean = [0.0, 0.0, 0.0]
    # elif dataset == "cifar10":
    #     std = [0.247, 0.243, 0.261]
    #     mean = [0.4914, 0.4822, 0.4465]
    # elif dataset == "cifar100":
    #     std = [0.2673342858792401, 0.2564384629170883, 0.27615047132568404]
    #     mean = [0.5070751592371323, 0.48654887331495095, 0.4409178433670343]
    # elif dataset == "imagenet":
    #     std = [0.229, 0.224, 0.225]
    #     mean = [0.485, 0.456, 0.406]
    # elif dataset == "facescrub":
    #     std = [0.5, 0.5, 0.5]
    #     mean = [0.5, 0.5, 0.5]

    trainTransform = transforms.Compose([transforms.ToTensor(),
                                         transforms.Normalize(mean, std)
                                         ])
    dataset = ImageTensorFolder(img_path=image_data_dir, tensor_path=tensor_data_dir, label_path=tensor_data_dir,
                                 img_fmt="jpg", tns_fmt="pt", lbl_fmt="label", transform=trainTransform, limited_num = limited_num)
    # dataset_size = len(dataset)
    # indices = list(range(dataset_size))
    # np.random.seed(shuffle_seed)
    # np.random.shuffle(indices)
    # test_indices = indices[0:]
    # test_sampler = SubsetRandomSampler(test_indices)

    testloader = torch.utils.data.DataLoader(dataset,
                                             batch_size=batch_size,
                                             shuffle=False, num_workers=0)
    return testloader


def apply_transform(batch_size, image_data_dir, tensor_data_dir, shuffle_seed = 123, dataset = None):
    """
    Loaders for the attacker's decoder training data (auxiliary images + smashed data), 90/10 train/val split.
    """
    std = [1.0, 1.0, 1.0]
    mean = [0.0, 0.0, 0.0]
    # if dataset is None:
    #     std = [1.0, 1.0, 1.0]
    #     mean = [0.0, 0.0, 0.0]
    # elif dataset == "cifar10":
    #     std = [0.247, 0.243, 0.261]
    #     mean = [0.4914, 0.4822, 0.4465]
    # elif dataset == "cifar100":
    #     std = [0.2673342858792401, 0.2564384629170883, 0.27615047132568404]
    #     mean = [0.5070751592371323, 0.48654887331495095, 0.4409178433670343]
    # elif dataset == "imagenet":
    #     std = [0.229, 0.224, 0.225]
    #     mean = [0.485, 0.456, 0.406]
    # elif dataset == "facescrub":
    #     std = [0.5, 0.5, 0.5]
    #     mean = [0.5, 0.5, 0.5]

    train_split = 0.9
    trainTransform = transforms.Compose([transforms.ToTensor(),
                                         transforms.Normalize(mean, std)
                                         ])
    dataset = ImageTensorFolder(img_path=image_data_dir, tensor_path=tensor_data_dir,
                                 img_fmt="jpg", tns_fmt="pt", transform=trainTransform)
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
                                              sampler=train_sampler)

    testloader = torch.utils.data.DataLoader(dataset,
                                             batch_size=batch_size,
                                             shuffle=False, num_workers=0,
                                             sampler=test_sampler)
    return trainloader, testloader

# [REMOVED] commented-out __main__ test of dropout_defense