##################################################################################
#
# SSIM (structural similarity) loss/metric for the replication of the ResSFL paper
# used for attacker-aware training (defensive decoder) and for evaluating the attack
# based on https://github.com/zlijingtao/ResSFL/blob/main/pytorch_ssim/__init__.py
# (originally fetched from https://github.com/Po-Hsun-Su/pytorch-ssim)
##################################################################################
#
# CHANGES FROM THE ORIGINAL SCRIPT:
# device handling: the Gaussian window is moved to the device and dtype of the input
#   images (window.to(img1.device, img1.dtype)) instead of only being moved when
#   img1.is_cuda -> works on CUDA, MPS and CPU
# SSIM.forward: the cached window is reused only if channel count, device and dtype
#   match the input (original compared tensor type strings only)
# the SSIM computation itself (_ssim, gaussian, create_window) is unchanged
##################################################################################

import torch
import torch.nn.functional as F
from torch.autograd import Variable
import numpy as np
from math import exp

def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)])
    return gauss/gauss.sum()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window

def _ssim(img1, img2, window, window_size, channel, size_average = True):
    mu1 = F.conv2d(img1, window, padding = window_size//2, groups = channel)
    mu2 = F.conv2d(img2, window, padding = window_size//2, groups = channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1*mu2

    sigma1_sq = F.conv2d(img1*img1, window, padding = window_size//2, groups = channel) - mu1_sq
    sigma2_sq = F.conv2d(img2*img2, window, padding = window_size//2, groups = channel) - mu2_sq
    sigma12 = F.conv2d(img1*img2, window, padding = window_size//2, groups = channel) - mu1_mu2

    C1 = 0.01**2
    C2 = 0.03**2

    ssim_map = ((2*mu1_mu2 + C1)*(2*sigma12 + C2))/((mu1_sq + mu2_sq + C1)*(sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)

class SSIM(torch.nn.Module):
    def __init__(self, window_size = 11, size_average = True):
        super(SSIM, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = 1
        self.window = create_window(window_size, self.channel)

    def forward(self, img1, img2):
        (_, channel, _, _) = img1.size()

        # [CHANGED] reuse the cached window only if channels, device and dtype all match
        # (original: channel == self.channel and self.window.data.type() == img1.data.type())
        if (channel == self.channel and self.window.device == img1.device
                and self.window.dtype == img1.dtype):
            window = self.window
        else:
            window = create_window(self.window_size, channel)

            # [CHANGED] move the window to the images' device and dtype (CUDA, MPS or CPU)
            # (original: if img1.is_cuda: window = window.cuda(img1.get_device()); window = window.type_as(img1))
            window = window.to(img1.device, img1.dtype)

            self.window = window
            self.channel = channel


        return _ssim(img1, img2, window, self.window_size, channel, self.size_average)

def ssim(img1, img2, window_size = 11, size_average = True):
    (_, channel, _, _) = img1.size()
    window = create_window(window_size, channel)

    # [CHANGED] move the window to the images' device and dtype (CUDA, MPS or CPU)
    # (original: if img1.is_cuda: window = window.cuda(img1.get_device()); window = window.type_as(img1))
    window = window.to(img1.device, img1.dtype)

    return _ssim(img1, img2, window, window_size, channel, size_average)