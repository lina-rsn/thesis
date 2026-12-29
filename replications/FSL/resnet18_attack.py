"""
Encoder-decoder (autoencoder) reconstruction attack for the flat ResNet-18 in resources/resnet18.py.

Same attack as autoencoder_lenet / autoencoder_vgg16 in lenetAttack.py:
  - encoder = the attacker's OWN copy of the client layers, model[:CUTS[1]] (architecture known, victim's
    weights not known; with PRETRAINED=True both start from the same ImageNet weights, as with the repo's VGG16)
  - decoder = the encoder mirrored in reverse order, built from transposed convolutions
  - both are trained together on the attacker's auxiliary data to reconstruct the input (train_autoencoder),
    then only the decoder is applied to the victim's saved activations (attack_script.py).



Mirror rules (encoder module -> decoder module, applied in reverse order):
  BasicBlock(c_in -> c_out, stride s)  ->  InvBasicBlock(c_out -> c_in, upsample x s), with its own skip connection
  stem Conv2d(C -> 64)                 ->  [Upsample if the conv reduced size] + ConvTranspose2d(64 -> C) + Sigmoid
  BatchNorm2d / ReLU of the stem       ->  nothing (the inverse blocks have their own BN/ReLU)
  MaxPool2d / AdaptiveAvgPool2d        ->  Upsample back to the input size of that layer
  Flatten / Linear                     ->  not supported: cut before the classifier head (CUTS[1] <= 12)

Output: Sigmoid, because the repo's loaders give images in [0, 1] (ToTensor, no Normalize).
"""
import torch
from torch import nn
from torchvision.models.resnet import BasicBlock
from torchvision.utils import save_image

from ResNet18 import get_modelResNet18


class InvBasicBlock(nn.Module):
    """Mirror of a ResNet BasicBlock: maps the block's output shape back to its input shape."""

    def __init__(self, c_in, c_out, scale):
        super().__init__()
        if scale == 1:
            first = nn.ConvTranspose2d(c_in, c_out, kernel_size=3, stride=1, padding=1, bias=False)
        else:   # undo a stride-2 block: transposed conv with stride 2 doubles height and width
            first = nn.ConvTranspose2d(c_in, c_out, kernel_size=4, stride=2, padding=1, bias=False)
        self.main = nn.Sequential(
            first, nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c_out, c_out, kernel_size=3, stride=1, padding=1, bias=False), nn.BatchNorm2d(c_out))
        if scale == 1 and c_in == c_out:
            self.skip = nn.Identity()
        else:   # mirror of the encoder's downsample path
            self.skip = nn.Sequential(
                nn.ConvTranspose2d(c_in, c_out, kernel_size=scale, stride=scale, bias=False), nn.BatchNorm2d(c_out))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.main(x) + self.skip(x))


def _io_shapes(encoder, input_shape):
    """Input and output shape (C, H, W) of every encoder module, from one dummy forward pass."""
    shapes = []
    x = torch.zeros(1, *input_shape)
    was_training = encoder.training
    encoder.eval()
    with torch.no_grad():
        for m in encoder:
            y = m(x)
            shapes.append((tuple(x.shape[1:]), tuple(y.shape[1:])))
            x = y
    encoder.train(was_training)
    return shapes


def build_mirror_decoder(encoder, input_shape):
    """Decoder that maps encoder(x) back to x's shape, layer by layer in reverse order."""
    layers = []
    shapes = _io_shapes(encoder, input_shape)
    for m, (shape_in, shape_out) in reversed(list(zip(encoder, shapes))):
        if isinstance(m, (nn.Flatten, nn.Linear)):
            raise NotImplementedError('cut lies in the classifier head; use CUTS[1] <= 12 for ResNet-18 (small_input)')
        (c_in, h_in, w_in), (c_out, h_out, w_out) = shape_in, shape_out
        if isinstance(m, BasicBlock):
            layers.append(InvBasicBlock(c_out, c_in, scale=h_in // h_out))
        elif isinstance(m, (nn.MaxPool2d, nn.AdaptiveAvgPool2d, nn.AvgPool2d)):
            layers.append(nn.Upsample(size=(h_in, w_in), mode='nearest'))
        elif isinstance(m, nn.Conv2d):   # the stem conv: last decoder layer, back to image channels
            if (h_in, w_in) != (h_out, w_out):
                layers.append(nn.Upsample(size=(h_in, w_in), mode='nearest'))
            layers.append(nn.ConvTranspose2d(c_out, c_in, kernel_size=3, stride=1, padding=1))
        elif isinstance(m, (nn.BatchNorm2d, nn.ReLU)):
            continue
        else:
            raise NotImplementedError('no mirror rule for ' + type(m).__name__)
    layers.append(nn.Sigmoid())
    return nn.Sequential(*layers)


class autoencoder_resnet18(nn.Module):
    """Drop-in counterpart to autoencoder_lenet / autoencoder_vgg16 (same constructor idea, same forward(x, epoch))."""

    def __init__(self, n_classes=10, CUTS=[0, 5], in_channels=3, img_size=32, pretrained=True):
        super().__init__()
        self.CUTS = CUTS
        # attacker's own ResNet-18, same construction as the victim's (resources/resnet18.py)
        self.encoder_full = get_modelResNet18(n_classes, in_channels=in_channels, pretrained=pretrained)
        self.encoder = nn.Sequential(*list(self.encoder_full[:CUTS[1]]))
        self.decoder = build_mirror_decoder(self.encoder, (in_channels, img_size, img_size))

    def forward(self, x, epoch=None):
        return self.decoder(self.encoder(x))


if __name__ == '__main__':
    for cut in (3, 5, 7, 9, 11):
        ae = autoencoder_resnet18(CUTS=[0, cut])
        z = ae.encoder(torch.zeros(2, 3, 32, 32))
        print('CUTS[1]={:>2}  activation {}  ->  reconstruction {}'.format(
            cut, list(z.shape[1:]), list(ae.decoder(z).shape[1:])))


def to_img(x, dim):
        x = 0.5 * (x + 1)
        x = x.clamp(0, 1)
        x = x.view(x.size(0), -1, dim, dim)   # CHANGED: was hard-coded 3 channels; -1 also works for 1-channel MNIST
        return x

def train_autoencoder(dataloaders, logger, device, wd, constant):
    # ADDED: ResNet-18 attack (MODEL = 'resnet18' in config.py), see attacker/resnet18Attack.py.
    if getattr(constant, 'MODEL', None) == 'resnet18':
        model = autoencoder_resnet18(CUTS=constant.CUTS, in_channels= 3,
                                     pretrained=getattr(constant, 'PRETRAINED', False))
    
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=constant.LR,
                                weight_decay=1e-5)

    for epoch in range(constant.ATTACKER_EPOCHS):
        for data in dataloaders['train']:
            img, _ = data
            img = img.to(device)

            # label_in_list = label.flatten().tolist()
            # logger.debug("label:  " + " ".join(str(x) for x in label_in_list))
            # ===================forward=====================
            output = model.forward(img, epoch)
            loss = criterion(output, img)
            # ===================backward====================
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        # ===================log========================
        # print('epoch [{}/{}], loss:{:.4f}'
        #     .format(epoch+1, constant.ATTACKER_EPOCHS, loss.item()))
        logger.debug('epoch [{}/{}], loss:{:.4f}'
            .format(epoch+1, constant.ATTACKER_EPOCHS, loss.item()))

        picbefore = to_img(img.data, img.data.shape[2])
        picafter = to_img(output.data, img.data.shape[2])

        save_image(picbefore, wd+'/reconstrucion/attacker_'+constant.INTERMEDIATE_DATA_DIR+'image_{}_before.png'.format(epoch))
        save_image(picafter, wd+'/reconstrucion/attacker_'+constant.INTERMEDIATE_DATA_DIR+'image_{}_after.png'.format(epoch))
    # ADDED: eval mode before the decoder is applied to the victim's activations. The ResNet-18 decoder has
    # BatchNorm, which would otherwise use the statistics of each victim batch. The LeNet/VGG16 decoders have no
    # BatchNorm/Dropout, so this changes nothing for them.
    model.eval()
    return model




def train_my_extended_model(dataloaders_, logger, device, constant):
    # ADDED: with MODEL = 'resnet18' the evaluation classifier is a ResNet-18 too, so only the architecture changes.
    if getattr(constant, 'MODEL', None) == 'resnet18':
        my_extended_model = get_modelResNet18(10, in_channels = 3,
                                              pretrained=getattr(constant, 'PRETRAINED', False))
    
    my_extended_model = my_extended_model.to(device)
    optimizer = torch.optim.Adam(my_extended_model.parameters(), lr=constant.LR,
                                weight_decay=1e-5)
    for epoch in range(constant.ATTACKER_EPOCHS):
        my_extended_model.train()
        for img, labels in dataloaders_['train']:
            img = img.to(device)
            labels = labels.to(device)
            criterion = nn.CrossEntropyLoss()
            # ===================forward=====================
            output = my_extended_model.forward(img)
            loss = criterion(output, labels)
            # ===================backward====================
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        else:
            # ===================log========================
            # print('train epoch [{}/{}], loss:{:.4f}'
            #         .format(epoch+1, constant.ATTACKER_EPOCHS, loss.item()))
            logger.debug('train epoch [{}/{}], loss:{:.4f}'
                    .format(epoch+1, constant.ATTACKER_EPOCHS, loss.item()))

        my_extended_model.eval()
        with torch.no_grad():
            for img, labels in dataloaders_['val']:
                img = img.to(device)
                labels = labels.to(device)
                criterion = nn.CrossEntropyLoss()
                # ===================forward=====================
                output = my_extended_model.forward(img)
                loss = criterion(output, labels)
                # ===================backward====================
            else:
                # ===================log========================
                # print('val   epoch [{}/{}], loss:{:.4f}'
                #         .format(epoch+1, constant.ATTACKER_EPOCHS, loss.item()))
                logger.debug('val   epoch [{}/{}], loss:{:.4f}'
                        .format(epoch+1, constant.ATTACKER_EPOCHS, loss.item()))
    return my_extended_model
