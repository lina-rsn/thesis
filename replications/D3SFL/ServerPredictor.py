##################################################################################
#
# serves for the replication of the D3SFL paper
# specifies the server-side model and the attack process
# based on https://github.com/Shawn-CT/D3SFL/blob/master/ServerPredictor.py
##################################################################################
# CHANGES:
# removed the defences to get a clean baseline
# added the attack architecture which wasn't there in the original code; 
# the attack simulation was stated in the paper
# ResNet18 insted of VGG model
# marked with #ADDED, #REMOVED, #MODIFIED
##################################################################################

import torch.nn as nn
import numpy as np
import torch
import torch.optim as optim
# REMOVED: from torch_geometric.data import Data  
from torch.utils.data import TensorDataset
import copy
import json  # ADDED: attack results are written as JSON
from torch.autograd import Variable
import os
from shutil import rmtree
import util
from ClientPredictor import ClientPredictor
from torchvision.utils import save_image
# REMOVED: from base_models.maskunit import Gumbel   (SFDS mask, D3SFL defence)
# REMOVED: from base_models.VGG import *             (model replaced by ResNet-18)
from ResNet import resnet18  # ADDED
from inversionModel import *  # kept: now used only by the attacker (server side)
# REMOVED: from base_models.subnetwork import *      (VDDD sub-networks, D3SFL defence)


class ServerPredictor(nn.Module):
    # MODIFIED: removed the defence arguments gan, gan_type, eta, Lambda, threshold, head_num_layer, num_head;
    # ADDED cutting_layer, num_client and attack_model
    def __init__(self, dataset, batch_size, lr, weight_decay, num_classes, save_dir,
                 server_epoch, client_sync_every_n_epoch, device, cutting_layer=2, num_client=2,
                 attack_model='res_normN4C64', *args, **kwargs):
        super().__init__()
        self.dataset = dataset

        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.server_epoch = server_epoch
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)  # ADDED: the save directory was never created
        self.num_classes = num_classes
        self.num_client = num_client  # ADDED: replaces the hard-coded 2 clients
        self.attack_model = attack_model  # ADDED

        # REMOVED: self.head_num_layer, self.num_head (VDDD)

        self.device = device
        self.clients = []

        # MODIFIED: ResNet-18 instead of vgg11_bn
        model = resnet18(cutting_layer=cutting_layer, num_client=num_client, num_class=num_classes)
        self.model = model
        self.best_avg_accu = 0
        # REMOVED: self.gan_type

        # REMOVED: cross-stitch unit self.A1,
        #          its optimizer self.optimizer and scheduler self.train_scheduler.

        # REMOVED: adversarial learning settings self.gan, self.gan_num_step, self.Lambda, self.eta

        feature_size = self.model.get_smashed_data_size()
        self.feature_size = feature_size
        print("Smashed data size (sent to the server): {}".format(tuple(feature_size[1:])))  # ADDED

        # warmup
        self.warm = 1

        if dataset == 'cifar100':
            # MODIFIED: also return which training images each client holds (attack victims)
            self.client_dataloader, self.client_indices = util.get_cifar100_trainloader(
                batch_size=batch_size, num_client=num_client, return_indices=True)
            self.test_dataloader = util.get_cifar100_testloader(batch_size=batch_size)
        elif dataset == 'cifar10':  # ADDED: CIFAR-10
            self.client_dataloader, self.client_indices = util.get_cifar10_trainloader(
                batch_size=batch_size, num_client=num_client, return_indices=True)
            self.test_dataloader = util.get_cifar10_testloader(batch_size=batch_size)
        else:  # ADDED
            raise ValueError("Unsupported dataset: {}".format(dataset))

        self.num_batches = len(self.client_dataloader[0])

        # REMOVED: client_init_subhead_list (VDDD)

        for id in range(num_client):  # MODIFIED: was range(2)
            client = ClientPredictor(
                model=model, client_id=id,
                sync_every_n_epoch=client_sync_every_n_epoch, dataloader=self.client_dataloader[id],
                lr=lr, weight_decay=weight_decay, device=device, num_batches=self.num_batches,
                batch_size=batch_size)
            # REMOVED: loading the common sub-head initialisation into client.sub_network
            self.clients.append(client)
        print("Finished initializing clients.")

        self.epoch_save_list = [1, 10, 20, 50, 100, 200]

    def average_weights(self, weights):
        w = weights
        w_avg = copy.deepcopy(w[0].state_dict())
        for key in w_avg.keys():
            for i in range(1, len(w)):
                w_avg[key] += w[i].state_dict()[key]
            w_avg[key] = torch.true_divide(w_avg[key], len(w))
        return w_avg

    # REMOVED: aggregate_local_train_state_dicts() (VDDD)

    # save client's model
    def save_model(self, epoch, is_best=False):
        if is_best:
            epoch = "best"

        # MODIFIED: os.path.join (save_dir is now a directory)
        torch.save(self.clients[0].encoder.state_dict(), os.path.join(self.save_dir, 'checkpoint_encoder_{}.pth'.format(epoch)))
        torch.save(self.clients[0].decoder.state_dict(), os.path.join(self.save_dir, 'checkpoint_decoder_{}.pth'.format(epoch)))
        torch.save(self.clients[0].classifier.state_dict(), os.path.join(self.save_dir, 'checkpoint_classifier_{}.pth'.format(epoch)))
        # REMOVED: torch.save(self.A1, ...) 

    # REMOVED: cross_stitch() (D3SFL server-side mixing of the two clients' features)

    # Train
    def train_cifar(self, glob_iter):
        for epoch in range(0, self.server_epoch):

            if glob_iter > self.warm:
                # REMOVED: self.train_scheduler.step(glob_iter)
                for client_i, client in enumerate(self.clients):
                    client.train_local_scheduler.step(glob_iter)
                    # REMOVED: client.gan_scheduler.step(glob_iter) 

            for iters in range(self.num_batches):
                # REMOVED: z_private / client_labels lists 
                for client_id, client in enumerate(self.clients):
                    try:
                        client.images, client.labels = next(client.iterator)
                        if client.images.size(0) != self.batch_size:
                            client.iterator = iter(client.dataloader)
                            client.images, client.labels = next(client.iterator)
                    except StopIteration:
                        client.iterator = iter(client.dataloader)
                        client.images, client.labels = next(client.iterator)

                    client.local_optimizer_zero_grad()
                    # REMOVED: self.optimizer.zero_grad() 
                    client.encoder.train()
                    client.decoder.train()
                    client.classifier.train()

                    x_private = client.images.to(self.device)
                    label_private = client.labels.to(self.device)

                    smashed_data = client.train_encode_forward(x_private)  # MODIFIED: single return value

                    # ADDED: explicit split. The server receives a detached copy of the smashed data, finishes
                    # the forward pass, computes the loss and sends the gradient w.r.t. the smashed data back.
                    server_input = smashed_data.detach().requires_grad_(True)

                    # REMOVED: cross-stitch of both clients' (masked) features
                    # REMOVED: torch.cat([encoding, non_encoding_utility, h], dim=1), which gave the
                    #          tail direct access to the unprotected encoder output
                    output = client.decoder(server_input)  # MODIFIED: was decoder(h1_)
                    output = output.view(output.size(0), -1)
                    output = client.classifier(output)

                    criterion = torch.nn.CrossEntropyLoss()
                    f_loss = criterion(output, label_private)
                    # REMOVED: f_loss += client.mask_loss * self.eta 
                    f_loss.backward()                      

                    smashed_data.backward(server_input.grad)  # ADDED: client-side backward with the returned gradient

                    client.local_utility_optimizer_step()
                    if glob_iter <= self.warm:
                        client.warmup_local_scheduler.step()

                # REMOVED: self.optimizer.step() 
                # REMOVED: "local IM train" block
                # REMOVED: "privacy train" block
                # REMOVED: local_privacy_optimizer_step() 

                w = []
                for client in self.clients:
                    w.append(client.encoder)
                global_weights = self.average_weights(w)

                for i in range(self.num_client):  # MODIFIED: was range(2)
                    self.clients[i].encoder.load_state_dict(global_weights)

                w = []
                for client in self.clients:
                    w.append(client.decoder)
                global_weights = self.average_weights(w)

                for i in range(self.num_client):  # MODIFIED: was range(2)
                    self.clients[i].decoder.load_state_dict(global_weights)

                w = []
                for client in self.clients:
                    w.append(client.classifier)
                global_weights = self.average_weights(w)

                for i in range(self.num_client):  # MODIFIED: was range(2)
                    self.clients[i].classifier.load_state_dict(global_weights)

                # REMOVED: aggregation of the VDDD sub-heads

            # REMOVED: once-per-epoch warmup_local_scheduler.step() 
            self.test(glob_iter=glob_iter)

            # REMOVED: Gumbel temperature...

    def test(self, glob_iter):
        avg_accu = 0
        val_loader = self.test_dataloader

        losses = util.AverageMeter()
        top1 = util.AverageMeter()
        criterion = nn.CrossEntropyLoss()
        for i, (input, target) in enumerate(val_loader):
            input = input.to(self.device)
            target = target.to(self.device)
            # MODIFIED: each client's model is evaluated on its own; no cross-stitch, no concatenation
            for client_i, client in enumerate(self.clients):
                # REMOVED: client.iterator = iter(client.dataloader) (reset the training iterator on every test batch)
                client.encoder.eval()
                client.decoder.eval()
                client.classifier.eval()

                with torch.no_grad():
                    h = client.train_encode_forward(input)
                    output = client.decoder(h)
                    output = output.view(output.size(0), -1)
                    output = client.classifier(output)

                loss = criterion(output, target).float()
                prec1 = util.accuracy(output.float().data, target)[0]
                losses.update(loss.item(), input.size(0))
                top1.update(prec1.item(), input.size(0))

        print('Test (epoch-{0}):\t'
                'Loss {loss.avg:.4f}\t'
                'Prec@1 {top1.avg:.3f}'.format(
            glob_iter, loss=losses,
            top1=top1), flush=True)
        avg_accu = top1.avg
        self.last_avg_accu = avg_accu  # ADDED: reported with the attack results
        if glob_iter in self.epoch_save_list:
            self.save_model(glob_iter, is_best=False)
        if avg_accu > self.best_avg_accu:
            self.save_model(glob_iter, is_best=True)
            self.best_avg_accu = avg_accu

    # ---------------------------------------------------------------------------------------------------------
    # Model inversion attack (server = honest-but-curious attacker).
    # ---------------------------------------------------------------------------------------------------------

    # ADDED: attacker's inversion model 'res_normN4C64'
    
    def build_attack_model(self):
        spec = self.attack_model
        input_nc, input_dim = self.feature_size[1], self.feature_size[2]
        if spec == "custom":
            return custom_AE(input_nc=input_nc, output_nc=3, input_dim=input_dim,
                             output_dim=32, activation="sigmoid")
        for prefix, cls in (("res_normN", res_normN_AE), ("conv_normN", conv_normN_AE)):
            if spec.startswith(prefix):
                N, internal_C = spec[len(prefix):].split("C")
                return cls(N=int(N), internal_nc=int(internal_C), input_nc=input_nc, output_nc=3,
                           input_dim=input_dim, output_dim=32, activation="sigmoid")
        raise ValueError("No such attack model type: {}".format(spec))

    # ADDED: run the attack against the current client model
    def MIA_attack(self, glob_iter, num_epochs=50, num_victim=1000, target_client=0):
        attack_dir = os.path.join(self.save_dir, 'attack_ep{}'.format(glob_iter))
        os.makedirs(attack_dir, exist_ok=True)
        client = self.clients[target_client]

        # auxiliary data is the test set (as in ResSFL/D3SFL) passed through a white-box copy of the client model
        aux_pairs = util.gen_ir(self.test_dataloader, client, self.device, self.dataset, root=attack_dir)
        trainloader, valloader = util.apply_transform(self.batch_size, aux_pairs, root=attack_dir)

        # training the attacker's inversion model on (smashed data -> image)
        decoder = self.build_attack_model()
        decoder.apply(init_weights)
        decoder.to(self.device)
        optimizer = torch.optim.Adam(decoder.parameters(), lr=1e-3)
        self.attack(num_epochs, decoder, optimizer, trainloader, valloader)
        decoder.load_state_dict(self.best_decoder)

        # inverting the smashed data of the victim client's training images
        victim_loader = util.get_victim_loader(self.dataset, self.client_indices[target_client][:num_victim],
                                               batch_size=self.batch_size)
        victim_pairs = self.save_image_act_pair(victim_loader, target_client, root=attack_dir)
        victim_testloader = util.apply_transform_test(self.batch_size, victim_pairs,
                                                      target_client=target_client, root=attack_dir)
        results = self.test_attack(decoder, victim_testloader, attack_dir)
        results.update({"epoch": glob_iter, "test_acc": self.last_avg_accu, "attack_model": self.attack_model,
                        "target_client": target_client, "num_victim": len(victim_pairs),
                        "num_aux": len(aux_pairs), "attack_epochs": num_epochs})
        with open(os.path.join(attack_dir, 'results.json'), 'w') as f:
            json.dump(results, f, indent=1)
        print("Attack (epoch-{}): MSE {:.4f}  PSNR {:.2f}  SSIM {:.4f}".format(
            glob_iter, results["mse"], results["psnr"], results["ssim"]), flush=True)
        # ADDED: delete the ~10k auxiliary images; the victim images stay next to the reconstructions
        rmtree(os.path.join(attack_dir, 'tmp'), ignore_errors=True)
        return results

    # ADDED: evaluate the trained inversion model on the victim's smashed data
    def test_attack(self, decoder, victim_testloader, attack_dir):
        decoder.eval()
        mse, psnr, ssim = [], [], []
        saved = False
        with torch.no_grad():
            for img, ir, label in victim_testloader:
                img = img.type(torch.FloatTensor).to(self.device)
                ir = ir.type(torch.FloatTensor).to(self.device)
                rec = decoder(ir)
                mse.append(((rec - img) ** 2).flatten(1).mean(1))
                psnr.append(util.psnr(rec, img))
                ssim.append(util.ssim(rec, img))
                if not saved:  # first row: originals, second row: reconstructions
                    save_image(torch.cat([img[:16], rec[:16]]), os.path.join(attack_dir, 'reconstruction.png'), nrow=16)
                    saved = True
        return {"mse": torch.cat(mse).mean().item(), "psnr": torch.cat(psnr).mean().item(),
                "ssim": torch.cat(ssim).mean().item()}

    # MODIFIED: takes a loader over the victim images (was a single batch `input, target`) and a root directory
    def save_image_act_pair(self, victim_loader, client_id, root='.'):

        test_pairs = []
        img_dir = os.path.join(root, 'attack_' + str(client_id))  # MODIFIED: root-relative
        os.makedirs(img_dir, exist_ok=True)
        file_id = 0
        self.clients[client_id].encoder.eval()
        for input, target in victim_loader:  # ADDED: loop over all victim batches
            input = input.to(self.device)
            with torch.no_grad():
                save_activation = self.clients[client_id].train_encode_forward(input)  # MODIFIED: single return value
                save_activation = save_activation.float().cpu()

            for j in range(input.size(0)):
                img = input[None, j, :, :, :]
                img = util.denormalize(img, self.dataset)
                inp_img_path = os.path.join(img_dir, "{}.png".format(file_id))  # MODIFIED: .png instead of .jpg
                save_image(img, inp_img_path)
                file_id += 1
                test_pairs.append((save_activation[None, j, :, :], target[None, j]))

        return test_pairs

    def attack(self, num_epochs, decoder, optimizer, trainloader, testloader, loss_type="MSE"):
        round_ = 0
        min_val_loss = 999.
        train_losses = util.AverageMeter()
        val_losses = util.AverageMeter()

        # Optimize based on MSE distance
        if loss_type == "MSE":
            criterion = nn.MSELoss()
        else:
            raise ("No such loss in attack")

        for epoch in range(round_ * num_epochs, (round_ + 1) * num_epochs):
            decoder.train()  # MODIFIED: moved inside the loop (validation below now switches to eval)
            for num, data in enumerate(trainloader, 1):
                img, ir = data
                img, ir = img.type(torch.FloatTensor), ir.type(torch.FloatTensor)
                img, ir = Variable(img).to(self.device), Variable(ir).to(self.device)

                output = decoder(ir)

                if loss_type == "MSE":
                    reconstruction_loss = criterion(output, img)

                else:
                    raise ("No such loss in attack")
                train_loss = reconstruction_loss

                optimizer.zero_grad()
                train_loss.backward()
                optimizer.step()

                train_losses.update(train_loss.item(), ir.size(0))

            decoder.eval()
            epoch_val = util.AverageMeter()  # ADDED: per-epoch validation loss used for model selection
            with torch.no_grad():
                for num, data in enumerate(testloader, 1):
                    img, ir = data

                    img, ir = img.type(torch.FloatTensor), ir.type(torch.FloatTensor)
                    img, ir = Variable(img).to(self.device), Variable(ir).to(self.device)

                    output = decoder(ir)

                    reconstruction_loss = criterion(output, img)
                    val_loss = reconstruction_loss
                    val_losses.update(val_loss.item(), ir.size(0))
                    epoch_val.update(val_loss.item(), ir.size(0))

            # store a deep copy (decoder.state_dict() returns references, so the "best" decoder was always the last)
            if loss_type == "MSE" and epoch_val.avg < min_val_loss:
                min_val_loss = epoch_val.avg
                self.best_decoder = copy.deepcopy(decoder.state_dict())

            print(
                "epoch [{}/{}], train_loss {train_losses.val:.4f} ({train_losses.avg:.4f}), val_loss {val_losses.val:.4f} ({val_losses.avg:.4f})".format(
                    epoch + 1,
                    num_epochs, train_losses=train_losses, val_losses=val_losses), flush=True)
        if loss_type == "MSE":
            print("Best Validation Loss is {}".format(min_val_loss))


# ADDED: weight initialisation for the attacker's inversion model (same as the removed client-side local_AE)
def init_weights(m):
    if type(m) == nn.Linear:
        torch.nn.init.xavier_uniform_(m.weight, gain=1.0)
        if m.bias is not None:
            m.bias.data.zero_()
    if type(m) == nn.Conv2d or type(m) == nn.ConvTranspose2d:
        torch.nn.init.xavier_uniform_(m.weight, gain=1.0)
        if m.bias is not None:
            m.bias.data.zero_()
