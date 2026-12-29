##################################################################################
#
# serves for the replication of the D3SFL paper
# provides the ResNet18 model
#
##################################################################################

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


def init_weights(m):  # same initialisation as base_models/VGG.py
    if type(m) == nn.Linear:
        nn.init.xavier_uniform_(m.weight, gain=1.0)
        if m.bias is not None:
            m.bias.data.zero_()
    if type(m) == nn.Conv2d or type(m) == nn.ConvTranspose2d:
        nn.init.xavier_uniform_(m.weight, gain=1.0)
        if m.bias is not None:
            m.bias.data.zero_()


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out)


def make_stages(num_blocks):
    stages = [nn.Sequential(nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
                            nn.BatchNorm2d(64), nn.ReLU(inplace=True))]
    in_planes = 64
    for i, (planes, n) in enumerate(zip([64, 128, 256, 512], num_blocks)):
        layers = []
        for j in range(n):
            stride = 2 if (i > 0 and j == 0) else 1
            layers.append(BasicBlock(in_planes, planes, stride))
            in_planes = planes
        stages.append(nn.Sequential(*layers))
    return stages


class ResNet(nn.Module):
    """
    cutting_layer = number of stages kept on the client:
      1 -> stem                    smashed data 64 x 32 x 32 -> used
      2 -> stem + layer1           smashed data 64 x 32 x 32
      3 -> stem + layer1-2         smashed data 128 x 16 x 16
      4 -> stem + layer1-3         smashed data 256 x 8 x 8
    """

    def __init__(self, num_blocks, cutting_layer, num_client=1, num_class=10):
        super(ResNet, self).__init__()
        assert 1 <= cutting_layer <= 4
        stages = make_stages(num_blocks)
        local = nn.Sequential(*stages[:cutting_layer])
        cloud = nn.Sequential(*stages[cutting_layer:], nn.AdaptiveAvgPool2d((1, 1)))
        classifier = nn.Linear(512, num_class)
        for m in (local, cloud, classifier):
            m.apply(init_weights)

        self.current_client = 0
        self.local_list, self.cloud_list, self.classifier_list = [], [], []
        for i in range(num_client):
            self.local_list.append(local if i == 0 else copy.deepcopy(local))
            self.cloud_list.append(cloud if i == 0 else copy.deepcopy(cloud))
            self.classifier_list.append(classifier if i == 0 else copy.deepcopy(classifier))

        self.local = self.local_list[0]
        self.cloud = self.cloud_list[0]
        self.classifier = self.classifier_list[0]
        print("local head:")
        print(self.local)

    def switch_model(self, client_id):
        self.current_client = client_id
        self.local = self.local_list[client_id]

    def get_current_client(self):
        return self.current_client

    def get_smashed_data_size(self):
        with torch.no_grad():
            noise_input = torch.randn([1, 3, 32, 32])
            try:
                device = next(self.local.parameters()).device
                noise_input = noise_input.to(device)
            except StopIteration:
                pass
            was_training = self.local.training
            self.local.eval()
            smashed_data = self.local(noise_input)
            self.local.train(was_training)
        return smashed_data.size()

    def forward(self, x):
        self.local_output = self.local(x)
        x = self.cloud(self.local_output)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


def resnet18(cutting_layer, num_client=1, num_class=10):
    return ResNet([2, 2, 2, 2], cutting_layer, num_client=num_client, num_class=num_class)
