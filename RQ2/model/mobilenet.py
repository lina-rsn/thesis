# For RQ2: model architecture
# based on https://github.com/zlijingtao/ResSFL/blob/main/mobilenetv2.py
# mobilenet v2


import math
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from thop import profile

class Block(nn.Module):
    '''expand + depthwise + pointwise'''
    def __init__(self, in_planes, out_planes, expansion, stride):
        super(Block, self).__init__()
        self.stride = stride

        planes = expansion * in_planes
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, groups=planes, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, out_planes, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn3 = nn.BatchNorm2d(out_planes)

        self.shortcut = nn.Sequential()
        if stride == 1 and in_planes != out_planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_planes),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out = out + self.shortcut(x) if self.stride==1 else out
        return out

def init_weights(m):
    if type(m) == nn.Linear:
        nn.init.xavier_uniform_(m.weight, gain=1.0)
        if m.bias is not None: 
            m.bias.data.zero_()
    if type(m) == nn.Conv2d or type(m) == nn.ConvTranspose2d:
        nn.init.xavier_uniform_(m.weight, gain=1.0)
        if m.bias is not None: 
            m.bias.data.zero_()

class MobileNet(nn.Module):
    

    def __init__(self, feature, logger, num_client = 1, num_class = 10, initialize_different = False):
        super(MobileNet, self).__init__()
        # NOTE: change conv1 stride 2 -> 1 for CIFAR10
        self.current_client = 0

        self.local_list = []
        for i in range(num_client):
            if i == 0:
                self.local_list.append(feature[0])
                self.local_list[0].apply(init_weights)
            else:
                new_copy = copy.deepcopy(self.local_list[0])
                if torch.cuda.is_available():
                    new_copy = new_copy.cuda()
                self.local_list.append(new_copy)

                if initialize_different:
                    self.local_list[i].apply(init_weights)
                    
            for name, params in self.local_list[-1].named_parameters():
                print(name, 'of client', i, params.data[1][1])
                break

        # self.layers = self._make_layers(in_planes=32)

        self.local = self.local_list[0]
        self.cloud = feature[1]
        self.logger = logger
        self.initialize = True

        self.classifier = nn.Linear(1280, num_class)
        
        print("local:")
        print(self.local)
        print("cloud:")
        print(self.cloud)
        print("classifier:")
        print(self.classifier)

    def switch_model(self, client_id):
        self.current_client = client_id
        self.local = self.local_list[client_id]
    
    def get_current_client(self):
        return self.current_client

    def get_smashed_data_size(self):
            was_training = self.local.training # to prevent this influencing bn statistics
            self.local.eval()
            with torch.no_grad():
                noise_input = torch.randn([1, 3, 32, 32])
                try:
                    noise_input = noise_input.to(next(self.local.parameters()).device)
                except StopIteration:
                    pass
                size = self.local(noise_input).size()
            self.local.train(was_training)
            return size

    

    def forward(self, x):
        local_output = self.local(x)
        x = self.cloud(local_output)
        # NOTE: change pooling kernel_size 7 -> 4 for CIFAR10
        x = F.avg_pool2d(x, 4)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

# (expansion, out_planes, num_blocks, stride)
cfg = [(1,  16, 1, 1),
           (6,  24, 2, 1),  # NOTE: change stride 2 -> 1 for CIFAR10
           (6,  32, 3, 2),
           (6,  64, 4, 2),
           (6,  96, 3, 1),
           (6, 160, 3, 2),
           (6, 320, 1, 1)]

def make_layers(cutting_layer, cfg, in_planes):
        local_layer_list = []
        cloud_layer_list = []
        current_layer = 0
        in_channels = 3
        if cutting_layer > current_layer:
            local_layer_list.append(nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False))
            local_layer_list.append(nn.BatchNorm2d(32))
            in_channels = 32
        else:
            cloud_layer_list.append(nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False))
            cloud_layer_list.append(nn.BatchNorm2d(32))
        
        for expansion, out_planes, num_blocks, stride in cfg:
            current_layer += 1
            strides = [stride] + [1]*(num_blocks-1)
            for stride in strides:
                if cutting_layer > current_layer:
                    local_layer_list.append(Block(in_planes, out_planes, expansion, stride))
                    in_channels = out_planes
                else:
                    cloud_layer_list.append(Block(in_planes, out_planes, expansion, stride))
                in_planes = out_planes
        current_layer += 1
        if cutting_layer > current_layer:
            local_layer_list.append(nn.Conv2d(320, 1280, kernel_size=1, stride=1, padding=0, bias=False))
            local_layer_list.append(nn.BatchNorm2d(1280))
        else:
            cloud_layer_list.append(nn.Conv2d(320, 1280, kernel_size=1, stride=1, padding=0, bias=False))
            cloud_layer_list.append(nn.BatchNorm2d(1280))


        return nn.Sequential(*local_layer_list), nn.Sequential(*cloud_layer_list)


def MobileNetV2(cutting_layer, logger, num_client = 1, num_class = 10, initialize_different = False):
    return MobileNet(make_layers(cutting_layer,cfg, in_planes=32), logger, num_client = num_client, num_class = num_class, initialize_different = initialize_different)

