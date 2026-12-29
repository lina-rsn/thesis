##################################################################################
#
# serves for the replication of the resSFL paper
# establishes the model for later use in the split fed architecture
# based on https://github.com/zlijingtao/ResSFL/blob/main/resnet_cifar.py
#
##################################################################################
#
# CHANGES FROM THE ORIGINAL SCRIPT:
# added the resnet 18 model
# bottelneck removed ?
##################################################################################

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
import math
import copy
from thop import profile
import numpy as np

def init_weights(m):
    if isinstance(m, nn.Conv2d):
        n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
        m.weight.data.normal_(0, math.sqrt(2. / n))
        #m.bias.data.zero_()
    elif isinstance(m, nn.BatchNorm2d):
      m.weight.data.fill_(1)
      m.bias.data.zero_()
    elif isinstance(m, nn.Linear):
      init.kaiming_normal(m.weight)
      m.bias.data.zero_()


class BasicBlock(nn.Module): # for resnet18
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))



class CifarResNet18(nn.Module):
    """
    cutting_layer indexes this flat list (9 entries):
      0: stem (conv3x3 3->64, BN, ReLU)       -> 64 x 32 x 32
      1-2: stage 1 blocks (64,  stride 1)     -> 64 x 32 x 32
      3-4: stage 2 blocks (128, stride 2)     -> 128 x 16 x 16
      5-6: stage 3 blocks (256, stride 2)     -> 256 x 8 x 8
      7-8: stage 4 blocks (512, stride 2)     -> 512 x 4 x 4
    The client gets layers[:cutting_layer], the server the rest.
    """

    def __init__(self, cutting_layer, logger, num_client=1, num_class=10,
                 initialize_different=False, adds_bottleneck=False,
                 bottleneck_option="C8S1", input_size=32):
        super().__init__()
        self.current_client = 0
        self.input_size = input_size

        layers = [nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )]
        in_planes = 64
        for planes, stride in [(64, 1), (128, 2), (256, 2), (512, 2)]:
            for s in (stride, 1):
                layers.append(BasicBlock(in_planes, planes, s))
                in_planes = planes

        if cutting_layer > len(layers):
            print("Cutting layer is greater than overall length of ResNet-18! Cloud is empty.")
        local_layer_list = layers[:cutting_layer]
        cloud_layer_list = layers[cutting_layer:]

        with torch.no_grad():
            in_channels = nn.Sequential(*local_layer_list)(
                torch.randn(1, 3, input_size, input_size)).size(1)
        print("in_channels is {}".format(in_channels))

        #skipping the bottelneck

        self.local = nn.Sequential(*local_layer_list)
        self.cloud = nn.Sequential(*cloud_layer_list)

        # Plain list on purpose, as in resnet_cifar.py: only the active
        # client (self.local) is a registered submodule.
        self.local_list = []
        for i in range(num_client):
            if i == 0:
                self.local_list.append(self.local)
                self.local_list[0].apply(init_weights)
            else:
                new_copy = copy.deepcopy(self.local_list[0])
                if torch.cuda.is_available():
                    new_copy = new_copy.cuda()
                self.local_list.append(new_copy)
                if initialize_different:
                    self.local_list[i].apply(init_weights)

        self.logger = logger
        self.classifier = nn.Linear(512 * BasicBlock.expansion, num_class)

        # Same as resnet_cifar.py: only top-level Conv2d modules of the cloud
        # (i.e. a bottleneck conv) are re-initialised; the server's ResNet
        # blocks and the classifier keep PyTorch's default init.
        for m in self.cloud:
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
                if m.bias is not None:
                    m.bias.data.zero_()

    def switch_model(self, client_id):
        self.current_client = client_id
        self.local = self.local_list[client_id]

    def get_smashed_data_size(self):
        with torch.no_grad():
            x = torch.randn(1, 3, self.input_size, self.input_size)
            try:
                x = x.to(next(self.local.parameters()).device)
            except StopIteration:
                pass
            return self.local(x).size()

    def forward(self, x):
        self.local_output = self.local(x)
        x = self.cloud(self.local_output)
        x = F.adaptive_avg_pool2d(x, 1)  # works for any input resolution
        x = x.view(x.size(0), -1)
        return self.classifier(x)


# def test():
#     net = ResNet20(1, None)
#     y = net(torch.randn(1, 3, 32, 32))
#     print(y.size())

# test()
