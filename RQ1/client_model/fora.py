##################################################################################
# FORA (Feature-Oriented Reconstruction Attack) for the SFL replication
# based on https://github.com/X1aoyangXu/FORA (commit 92830f2)
##################################################################################

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def mk_mmd(z_s, z_t, alphas=(0.125, 0.25, 0.5, 1.0, 2.0)):
    z_s, z_t = z_s.flatten(1), z_t.flatten(1)
    n = z_s.size(0)
    assert z_t.size(0) == n, "FORA's MK-MMD needs equal batch sizes"
    x = torch.cat([z_s, z_t], 0)
    sq = (x * x).sum(1, keepdim=True)
    d2 = (sq + sq.t() - 2.0 * x @ x.t()).clamp_min(0)          
    mean_d2 = d2.detach().mean()
    k = sum(torch.exp(-d2 / (2.0 * a * mean_d2)) for a in alphas)
    k_ss, k_tt, k_st = k[:n, :n], k[n:, n:], k[:n, n:]
    off = lambda kk: (kk.sum() - kk.diagonal().sum()) / (n * (n - 1))
    return off(k_ss) + off(k_tt) - 2.0 * k_st.mean() + 2.0 / (n - 1)


# builds vgg style client network
def make_substitute(smashed_shape, input_size=32, in_channels=3, min_width=32):

    C, H, W = smashed_shape
    n_down = int(round(math.log2(input_size // H)))
    layers, c_in = [], in_channels
    if n_down == 0:                                           # e.g. ResNet-18 cut 1-3: 64x32x32
        widths, pools = [C], [False]
    else:
        widths = [max(min_width, C // 2 ** (n_down - 1 - i)) for i in range(n_down)]
        widths[-1] = C
        pools = [True] * n_down
    convs_per_stage = (2, 2, 3, 3, 3)
    for i, (w, pool) in enumerate(zip(widths, pools)):
        for _ in range(convs_per_stage[min(i, 4)]):
            layers += [nn.Conv2d(c_in, w, 3, padding=1), nn.BatchNorm2d(w), nn.ReLU(inplace=True)]
            c_in = w
        if pool:
            layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class _ResBlock(nn.Module):                                   # FORA repo ResBlock, bn=False
    def __init__(self, c):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        out = self.conv2(F.relu(self.conv1(F.relu(x))))
        return out + x


def make_discriminator(smashed_shape, width=256, n_res=6):
 
    C, H, _ = smashed_shape
    layers, c_in, h = [], C, H
    first = True
    while h > 4:                                              # ReLU only between stride convs (as in repo)
        c_out = 128 if (first and h > 8) else width
        if not first:
            layers.append(nn.ReLU())
        layers += [nn.Conv2d(c_in, c_out, 3, 2, 1)] # getting h=4 for further layers to handle
        c_in, h, first = c_out, h // 2, False
    if first:                                                 # no downsampling needed (H <= 4): repo uses conv s1
        layers += [nn.Conv2d(c_in, width, 3, 1, 1)]
    layers += [_ResBlock(width) for _ in range(n_res)]
    layers += [nn.Conv2d(width, width, 3, 2, 1), nn.Flatten(), nn.Linear(width * ((h + 1) // 2) ** 2, 1)]
    return nn.Sequential(*layers)


def make_decoder(smashed_shape, output_size=32, out_channels=3, activation="sigmoid"):
    
    C, H, _ = smashed_shape
    n_up = int(round(math.log2(output_size // H)))
    widths = (256, 128, 64, 32, 16)
    layers, c_in = [], C
    if n_up == 0:
        layers += [nn.Conv2d(c_in, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.LeakyReLU(0.2, inplace=True)]
        c_in = 256
    for i in range(n_up):
        w = widths[min(i, len(widths) - 1)]
        layers += [nn.ConvTranspose2d(c_in, w, 3, 2, 1, output_padding=1), nn.BatchNorm2d(w),
                   nn.LeakyReLU(0.2, inplace=True)]
        c_in = w
    layers += [nn.Conv2d(c_in, out_channels, 3, 1, 1), nn.BatchNorm2d(out_channels)]
    layers += [nn.Tanh() if activation == "tanh" else nn.Sigmoid()]
    return nn.Sequential(*layers)


# attacker
class FORA:

    def __init__(self, smashed_shape, aux_dataset, to_image, device, batch_size=64, lr=1e-4, dlr=3e-4,
                 a=0.8, gp_weight=1000.0, seed=0, input_size=32, decoder_bn_side_effect=True):
        
        self.device, self.a, self.gp_weight, self.to_image = device, a, gp_weight, to_image
        self.batch_size, self.decoder_bn_side_effect = batch_size, decoder_bn_side_effect
        self.smashed_shape = tuple(smashed_shape)
        self.gen = torch.Generator().manual_seed(seed)                                         

        with torch.random.fork_rng(devices=[]):                                                
            torch.manual_seed(seed)
            self.substitute = make_substitute(self.smashed_shape, input_size).to(device)     
            self.discriminator = make_discriminator(self.smashed_shape).to(device)                         
            self.decoder = make_decoder(self.smashed_shape, input_size).to(device)            
        self.opt_sub = torch.optim.Adam(self.substitute.parameters(), lr=lr)                  
        self.opt_discriminator = torch.optim.Adam(self.discriminator.parameters(), lr=dlr)                   
        self.opt_dec = torch.optim.Adam(self.decoder.parameters(), lr=lr)                      

        self.aux_loader = torch.utils.data.DataLoader(aux_dataset, batch_size=batch_size, shuffle=True,
                                                      drop_last=True, generator=self.gen, num_workers=0)
        self._aux_iter = iter(self.aux_loader)
        self.n_steps = 0

    def _next_aux(self):
        try:
            x, _ = next(self._aux_iter)
        except StopIteration:
            self._aux_iter = iter(self.aux_loader)
            x, _ = next(self._aux_iter)
        return x.to(self.device)

    def _gradient_penalty(self, x, x_gen):                       
        eps = torch.rand([x.shape[0], 1, 1, 1], generator=self.gen).to(self.device)           
        x_hat = (eps * x + (1 - eps) * x_gen).requires_grad_(True)
        d_hat = self.discriminator(x_hat)
        g = torch.autograd.grad(outputs=d_hat, inputs=x_hat, grad_outputs=torch.ones_like(d_hat),
                                retain_graph=True, create_graph=True, only_inputs=True)[0]
        return ((g.view(g.size(0), -1).norm(2, dim=1) - 1) ** 2).mean()

    def step(self, z_priv):
        z_priv = z_priv.detach().to(self.device)
        assert z_priv.size(0) == self.batch_size, "repo requires equal private / auxiliary batch sizes"
        x_aux = self._next_aux()
        self.substitute.train()                                 
        self.decoder.train()
        self.discriminator.train()

        self.opt_sub.zero_grad()
        z_sub = self.substitute(x_aux)
        mmd = mk_mmd(z_priv, z_sub)                             
        d_sub = self.discriminator(z_sub)
        loss_sub = (1 - self.a) * torch.mean(d_sub) + self.a * mmd
        loss_sub.backward()
        self.opt_sub.step()

        with torch.no_grad():
            dec_in = self.substitute(x_aux).detach()            
        loss_dec = F.mse_loss(self.decoder(dec_in), self.to_image(x_aux))               
        self.opt_dec.zero_grad()
        loss_dec.backward()
        self.opt_dec.step()

        self.opt_discriminator.zero_grad()
        z_sub_ = z_sub.detach()                                  
        loss_true = torch.mean(self.discriminator(z_priv))
        loss_fake = -torch.mean(self.discriminator(z_sub_))
        vanilla_d = loss_true + loss_fake
        loss_d = vanilla_d + self.gp_weight * self._gradient_penalty(z_sub_, z_priv)
        loss_d.backward()
        self.opt_discriminator.step()

        if self.decoder_bn_side_effect:
            with torch.no_grad():
                self.decoder(z_priv)

        self.n_steps += 1
        return {"mmd": mmd.item(), "loss_sub": loss_sub.item(), "loss_decoder": loss_dec.item(),
                "vanilla_d": vanilla_d.item(), "loss_d": loss_d.item()}

    @torch.no_grad()
    def evaluate(self, x_priv, z_priv, client_model, psnr_fn, ssim_fn):

        self.decoder.eval()
        rec = self.decoder(z_priv.to(self.device))
        img = self.to_image(x_priv.to(self.device))
        psnr = torch.stack([psnr_fn(img[i:i + 1], rec[i:i + 1]) for i in range(img.size(0))]).mean()
        ssim = ssim_fn(rec, img)
        sub_, cli_ = copy.deepcopy(self.substitute).train(), copy.deepcopy(client_model).train()
        x = x_priv.to(self.device)
        feat_mse = F.mse_loss(sub_(x), cli_(x))
        self.decoder.train()
        return {"psnr": psnr.item(), "ssim": ssim.item(), "feature_mse": feat_mse.item(),
                "mse": F.mse_loss(rec, img).item()}

    def state_dict(self):
        return {"smashed_shape": self.smashed_shape, "n_steps": self.n_steps,
                "substitute": self.substitute.state_dict(), "discriminator": self.discriminator.state_dict(),
                "decoder": self.decoder.state_dict(), "opt_sub": self.opt_sub.state_dict(),
                "opt_discriminator": self.opt_discriminator.state_dict(), "opt_dec": self.opt_dec.state_dict()}