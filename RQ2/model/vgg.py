# For RQ2: model architecture
# based on https://github.com/zlijingtao/ResSFL/blob/main/vgg.py
# vgg 16 bn will be used, as it more comparable to resnet18 than other versions (in terms of parameter number and depth)
import math
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.nn.functional import sigmoid
import torch.nn.functional as F
from thop import profile
__all__ = [
    'VGG', 'vgg11', 'vgg11_bn', 'vgg13', 'vgg13_bn', 'vgg16', 'vgg16_bn',
    'vgg19_bn', 'vgg19',
]

def init_weights(m):
    if type(m) == nn.Linear:
        nn.init.xavier_uniform_(m.weight, gain=1.0)
        if m.bias is not None: 
            m.bias.data.zero_()
    if type(m) == nn.Conv2d or type(m) == nn.ConvTranspose2d:
        nn.init.xavier_uniform_(m.weight, gain=1.0)
        if m.bias is not None: 
            m.bias.data.zero_()

class VGG(nn.Module):
    '''
    VGG model 
    '''
    def __init__(self, feature, logger, num_client = 1, num_class = 10, initialize_different = False):
        super(VGG, self).__init__()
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
                    
            # for name, params in self.local_list[-1].named_parameters():
            #     print(name, 'of client', i, params.data[1][1])
            #     break
        self.local = self.local_list[0]
        self.cloud = feature[1]
        self.logger = logger
        classifier_list = [nn.Dropout(),
            nn.Linear(512, 512),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(512, 512),
            nn.ReLU(True)]
        classifier_list += [nn.Linear(512, num_class)]
        self.classifier = nn.Sequential(*classifier_list)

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
        self.local_output = self.local(x)
        x = self.cloud(self.local_output)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x



def make_layers(cutting_layer,cfg, batch_norm=False):
    local = []
    cloud = []
    in_channels = 3
    
    #Modified Local part - Experimental feature
    channel_mul = 1
    for v_idx,v in enumerate(cfg):
        if v_idx < cutting_layer - 1:
            if v == 'M':
                local += [nn.MaxPool2d(kernel_size=2, stride=2)]
            else:
                conv2d = nn.Conv2d(in_channels, int(v * channel_mul), kernel_size=3, padding=1)
                if batch_norm:
                    local += [conv2d, nn.BatchNorm2d(int(v * channel_mul)), nn.ReLU(inplace=True)]
                else:
                    local += [conv2d, nn.ReLU(inplace=True)]
                in_channels = int(v * channel_mul)
        elif v_idx == cutting_layer - 1:
            if v == 'M':
                local += [nn.MaxPool2d(kernel_size=2, stride=2)]
            else:
                conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=1)
                if batch_norm:
                    local += [conv2d, nn.BatchNorm2d(int(v * channel_mul)), nn.ReLU(inplace=True)]
                else:
                    local += [conv2d, nn.ReLU(inplace=True)]
                in_channels = v
        else:   
            if v == 'M':
                cloud += [nn.MaxPool2d(kernel_size=2, stride=2)]
            else:
                conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=1)
                if batch_norm:
                    cloud += [conv2d, nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
                else:
                    cloud += [conv2d, nn.ReLU(inplace=True)]
                in_channels = v

    return nn.Sequential(*local), nn.Sequential(*cloud)


cfg = {
    'A': [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
    'B': [64, 64, 'M', 128, 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
    'D': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512, 'M'],
    'E': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M', 512, 512, 512, 512, 'M', 
          512, 512, 512, 512, 'M'],
}


def vgg11(cutting_layer, logger, num_client = 1, num_class = 10, initialize_different = False):
    """VGG 11-layer model (configuration "A")"""
    return VGG(make_layers(cutting_layer,cfg['A'], batch_norm=False), logger, num_client = num_client, num_class = num_class, initialize_different = initialize_different)


def vgg11_bn(cutting_layer, logger, num_client = 1, num_class = 10, initialize_different = False):
    """VGG 11-layer model (configuration "A") with batch normalization"""
    return VGG(make_layers(cutting_layer,cfg['A'], batch_norm=True), logger, num_client = num_client, num_class = num_class, initialize_different = initialize_different)


def vgg13(cutting_layer, logger, num_client = 1, num_class = 10, initialize_different = False):
    """VGG 13-layer model (configuration "B")"""
    return VGG(make_layers(cutting_layer,cfg['B'], batch_norm=False), logger, num_client = num_client, num_class = num_class, initialize_different = initialize_different)


def vgg13_bn(cutting_layer, logger, num_client = 1, num_class = 10, initialize_different = False):
    """VGG 13-layer model (configuration "B") with batch normalization"""
    return VGG(make_layers(cutting_layer,cfg['B'], batch_norm=True), logger, num_client = num_client, num_class = num_class, initialize_different = initialize_different)


def vgg16(cutting_layer, logger, num_client = 1, num_class = 10, initialize_different = False):
    """VGG 16-layer model (configuration "D")"""
    return VGG(make_layers(cutting_layer,cfg['D'], batch_norm=False), logger, num_client = num_client, num_class = num_class, initialize_different = initialize_different)


def vgg16_bn(cutting_layer, logger, num_client = 1, num_class = 10, initialize_different = False):
    """VGG 16-layer model (configuration "D") with batch normalization"""
    return VGG(make_layers(cutting_layer,cfg['D'], batch_norm=True), logger, num_client = num_client, num_class = num_class, initialize_different = initialize_different)


def vgg19(cutting_layer, logger, num_client = 1, num_class = 10, initialize_different = False):
    """VGG 19-layer model (configuration "E")"""
    return VGG(make_layers(cutting_layer,cfg['E'], batch_norm=False), logger, num_client = num_client, num_class = num_class, initialize_different = initialize_different)


def vgg19_bn(cutting_layer, logger, num_client = 1, num_class = 10, initialize_different = False):
    """VGG 19-layer model (configuration 'E') with batch normalization"""
    return VGG(make_layers(cutting_layer,cfg['E'], batch_norm=True), logger, num_client = num_client, num_class = num_class, initialize_different = initialize_different)