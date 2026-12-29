"""
ResNet-18 as a flat nn.Sequential, for use as `model_all` in the FSL scripts -> would not be possible to use the nested structure of torchvision.models.resnet18()
because of how the cut is written

structure: 

  idx  module                      output shape
   0   Conv2d 3x3, 64              [B,  64, 32, 32]
   1   BatchNorm2d(64)             [B,  64, 32, 32]
   2   ReLU                        [B,  64, 32, 32]       CUTS[1]=3: cut after the stem
   3   layer1.0 BasicBlock(64)     [B,  64, 32, 32]
   4   layer1.1 BasicBlock(64)     [B,  64, 32, 32]      
   5   layer2.0 BasicBlock(128,stride = 2) [B, 128, 16, 16]
   6   layer2.1 BasicBlock(128)    [B, 128, 16, 16]      
   7   layer3.0 BasicBlock(256,stride = 2) [B, 256,  8,  8]
   8   layer3.1 BasicBlock(256)    [B, 256,  8,  8]      
   9   layer4.0 BasicBlock(512,stride = 2) [B, 512,  4,  4]
  10   layer4.1 BasicBlock(512)    [B, 512,  4,  4]
  11   AdaptiveAvgPool2d(1)        [B, 512,  1,  1]
  12   Flatten                     [B, 512]
  13   Linear(512, n_classes)      [B, n_classes]


"""
import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights


def get_modelResNet18(n_classes=10, in_channels=3,  pretrained=False): # for cifar-10 
 
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    net = resnet18(weights=weights)

    stem = [nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False),
                net.bn1, net.relu]
    
    blocks = [block for layer in (net.layer1, net.layer2, net.layer3, net.layer4) for block in layer]
    head = [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, n_classes)]

    return nn.Sequential(*stem, *blocks, *head)


def print_layout(model, input_shape=(1, 3, 32, 32)):
    """Print index, module type and output shape -- use it to pick CUTS."""
    x = torch.zeros(input_shape)
    model.eval()
    with torch.no_grad():
        for i, m in enumerate(model):
            x = m(x)
            print('{:>3}  {:<22} {}'.format(i, type(m).__name__, list(x.shape)))


if __name__ == '__main__':
    print('CIFAR-10 (3x32x32):')
    print_layout(get_modelResNet18(10, in_channels=3), (1, 3, 32, 32))
    