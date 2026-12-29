##################################################################################
#
# serves for the replication of the D3SFL paper
# specifies the client-side model
# based on https://github.com/Shawn-CT/D3SFL/blob/master/ClientPredictor.py
##################################################################################
#                    CHANGES:
# removed attacker-aware training & defences to get a clean baseline
# marked with #ADDED, #REMOVED, #MODIFIED
#
##################################################################################

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import util
import copy
# REMOVED: from base_models.maskunit import Gumbel        (SFDS mask, D3SFL defence)
# REMOVED: from base_models.inversionModel import *       (client-side inversion model = attacker-aware training)
# REMOVED: from base_models.maskunit import *
# REMOVED: from base_models.subnetwork import *           (VDDD sub-networks, D3SFL defence)


def init_weights(m): # weight initialization
    if type(m) == nn.Linear:
        torch.nn.init.xavier_uniform_(m.weight, gain=1.0)
        if m.bias is not None:
            m.bias.data.zero_()
    if type(m) == nn.Conv2d or type(m) == nn.ConvTranspose2d:
        torch.nn.init.xavier_uniform_(m.weight, gain=1.0)
        if m.bias is not None:
            m.bias.data.zero_()

class ClientPredictor(nn.Module):
    
    def __init__(self, sync_every_n_epoch, dataloader, lr, weight_decay, device, batch_size, model, num_batches, client_id):
        super().__init__()
        self.sync_every_n_epoch = sync_every_n_epoch
        self.dataloader = dataloader
        self.iterator = iter(self.dataloader)
        self.lr = lr
        self.weight_decay = weight_decay
        self.device = device
        self.batch_size = batch_size
        self.encoding = None
        # REMOVED: self.encoding_utility_privacy, self.non_encoding_utility, self.encoding_subnetwork
        #          (outputs of the D3SFL modules)
        # REMOVED: self.head_num_layer, self.num_head (VDDD configuration)

        # encoder    = client-side model (runs on the client, produces the smashed data)
        # decoder    = server-side body, classifier = server-side output layer.
        
        self.encoder = model.local_list[client_id]
        self.decoder = model.cloud_list[client_id]
        self.classifier = model.classifier_list[client_id]

        self.encoder.to(self.device)
        self.decoder.to(self.device)
        self.classifier.to(self.device)
        self.params = list(self.encoder.parameters()) + list(self.decoder.parameters()) + list(self.classifier.parameters())
        self.optimizer = torch.optim.SGD(self.params, lr=self.lr, momentum=0.9, weight_decay=weight_decay)

        # warmup
        milestones = [60, 120, 160]
        self.warm = 1
        self.train_local_scheduler = torch.optim.lr_scheduler.MultiStepLR(self.optimizer, milestones=milestones,
                                                                    gamma=0.2) # learning rate decay
        self.warmup_local_scheduler = util.WarmUpLR(self.optimizer, num_batches * self.warm)

        # REMOVED: local inversion model self.local_AE (res_normN / conv_normN / custom AE),
        #          self.gan_optimizer and scheduler self.gan_scheduler.

        # REMOVED: self.gumbel_utility and self.optimizer_mask_utility (SFDS sparse binary mask)
        # REMOVED: self.sub_network (VDDD input-specific sub-networks)

    def train_encode_forward(self, x):
        # MODIFIED: the smashed data is now the plain output of the client-side model; in the org. paper it was passed
        # through the VDDD and the SFDS mask, and the method returned masked_encoding.
        temp_encoding = self.encoder(x)
        self.encoding = temp_encoding
        return self.encoding

    # REMOVED: mask_privacy_backward()        
    # REMOVED: local_privacy_optimizer_step() 

    def local_utility_optimizer_step(self):
        self.optimizer.step()
        # REMOVED: self.optimizer_mask_utility.step()
        # REMOVED: self.sub_network.subnetwork_optimizer_step()

    def local_optimizer_zero_grad(self):
        self.optimizer.zero_grad()
        # REMOVED: self.optimizer_mask_utility.zero_grad()
        # REMOVED: self.sub_network.subnetwork_optimizer_zero_grad()
