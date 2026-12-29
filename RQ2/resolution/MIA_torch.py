##################################################################################
# implements the training, attack and the defenfces
# based on https://github.com/zlijingtao/ResSFL/blob/main/MIA_torch.py
##################################################################################


import torch
import numpy as np
import torch.nn as nn
from torch.serialization import save
import architectures_torch as architectures
from utils import setup_logger, accuracy, AverageMeter, WarmUpLR, apply_transform_test, apply_transform, TV, l2loss, get_PSNR
from utils import average_weights, prune_top_n_percent_left
from thop import profile
import logging
from torch.autograd import Variable
from resnet_cifar import CifarResNet18  
import pytorch_ssim
from torch.utils.tensorboard import SummaryWriter
import torch.nn.functional as F
import torchvision
from torchvision.utils import save_image
from datetime import datetime
import os
from shutil import rmtree
from datasets_torch import get_cifar100_trainloader, get_cifar100_testloader, get_cifar10_trainloader, \
    get_cifar10_testloader, get_tinyimagenet_bothloader, get_imagenette_trainloader, get_imagenette_testloader
from torchmetrics.image.fid import FrechetInceptionDistance  


def init_weights(m): # weight initialization
    if type(m) == nn.Linear:
        torch.nn.init.xavier_uniform_(m.weight, gain=1.0)
        if m.bias is not None:
            m.bias.data.zero_()
    if type(m) == nn.Conv2d or type(m) == nn.ConvTranspose2d:
        torch.nn.init.xavier_uniform_(m.weight, gain=1.0)
        if m.bias is not None:
            m.bias.data.zero_()


def denormalize(x, dataset): # normalize a zero mean, std = 1 to range [0, 1]
    
    if dataset == "cifar10":
        std = [0.247, 0.243, 0.261]
        mean = [0.4914, 0.4822, 0.4465]
    elif dataset == "cifar100":
        std = [0.2673342858792401, 0.2564384629170883, 0.27615047132568404]
        mean = [0.5070751592371323, 0.48654887331495095, 0.4409178433670343]
    elif dataset == "imagenette":
        std = [0.229, 0.224, 0.225]
        mean = [0.485, 0.456, 0.406]
    # 3, H, W, B
    tensor = x.clone().permute(1, 2, 3, 0)
    for t, m, s in zip(range(tensor.size(0)), mean, std):
        tensor[t] = (tensor[t]).mul_(s).add_(m)
    # B, 3, H, W
    return torch.clamp(tensor, 0, 1).permute(3, 0, 1, 2)


def save_images(input_imgs, output_imgs, epoch, path, offset=0, batch_size=64): # saved image from tensor to jpg
    """
    """
    input_prefix = "inp_"
    output_prefix = "out_"
    out_folder = "{}/{}".format(path, epoch)
    out_folder = os.path.abspath(out_folder)
    if not os.path.isdir(out_folder):
        os.makedirs(out_folder)
    for img_idx in range(output_imgs.shape[0]):
        inp_img_path = "{}/{}{}.jpg".format(out_folder, input_prefix, offset * batch_size + img_idx)
        out_img_path = "{}/{}{}.jpg".format(out_folder, output_prefix, offset * batch_size + img_idx)

        if input_imgs is not None:
            save_image(input_imgs[img_idx], inp_img_path)
        if output_imgs is not None:
            save_image(output_imgs[img_idx], out_img_path)

class MIA: # main class for every thing

    def __init__(self, arch, cutting_layer, batch_size, n_epochs, scheme="V1_epoch", num_client=2, dataset="cifar10",
                 logger=None, save_dir=None,
                 collude_use_public=False, initialize_different=False, learning_rate=0.1, local_lr = -1,
                 gan_AE_type="custom", random_seed=123, client_sample_ratio = 1.0,
                 measure_option=False, save_more_checkpoints = False, dataset_portion = 1.0, noniid = 1.0, img_size = 32):
        torch.manual_seed(random_seed)
        np.random.seed(random_seed)
        
        self.arch = arch
        
        self.batch_size = batch_size
        self.lr = learning_rate
        self.img_size = img_size
        self.device = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available()
                      else "cpu")

        if local_lr == -1: # if local_lr is not set
            self.local_lr = self.lr
        else:
            self.local_lr = local_lr

        self.n_epochs = n_epochs
        self.measure_option = measure_option
        self.client_sample_ratio = client_sample_ratio
        self.dataset_portion = dataset_portion
        self.noniid_ratio = noniid
        self.save_more_checkpoints = save_more_checkpoints

        # setup save folder
        if save_dir is None:
            self.save_dir = "./saves/{}/".format(datetime.today().strftime('%m%d%H%M'))
        else:
            self.save_dir = str(save_dir) + "/"
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)

        tensorboard_path = str(save_dir) + "/tensorboard"
        if not os.path.isdir(tensorboard_path):
             os.makedirs(tensorboard_path)
        self.writer = SummaryWriter(log_dir=tensorboard_path)
        # setup logger
        model_log_file = self.save_dir + '/MIA.log'
        if logger is not None:
            self.logger = logger
        else:
            self.logger = setup_logger('{}_logger'.format(str(save_dir)), model_log_file, level=logging.DEBUG)
        
        self.warm = 1
        self.scheme = scheme

        # migrate old naming:
        if self.scheme == "V1":
            self.scheme = self.scheme + "_batch"
        # only the V1 scheme is supported 
        if self.scheme not in ("V1_batch", "V1_epoch"):
            raise ValueError("Only V1_batch and V1_epoch are supported, got {}".format(self.scheme))

        self.num_client = num_client
        self.dataset = dataset
        self.call_resume = False
        self.cutting_layer = cutting_layer

        if self.cutting_layer == 0:
            self.logger.debug("Centralized Learning Scheme:")
        if "CifarResNet18" in arch: 
            self.logger.debug("Split Learning Scheme: Overall Cutting_layer {}/9".format(self.cutting_layer))

        
        self.collude_use_public = collude_use_public
        self.initialize_different = initialize_different
        self.gan_AE_activation = "sigmoid"
        self.gan_AE_type = gan_AE_type

        # client sampling: dividing datasets to actual number of clients, self.num_clients is fake num of clients for ease of simulation.
        multiplier = 1/self.client_sample_ratio 
        actual_num_users = int(multiplier * self.num_client)
        self.actual_num_users = actual_num_users

        # setup dataset
        if self.dataset == "cifar10":
            self.client_dataloader, self.mem_trainloader, self.mem_testloader = get_cifar10_trainloader(batch_size=self.batch_size,
                                                                                                        num_workers=0,
                                                                                                        shuffle=True,
                                                                                                        num_client=actual_num_users,
                                                                                                        collude_use_public=self.collude_use_public,
                                                                                                        data_portion=self.dataset_portion, noniid_ratio = self.noniid_ratio)
            self.pub_dataloader, self.nomem_trainloader, self.nomem_testloader = get_cifar10_testloader(batch_size=self.batch_size,
                                                                                                        num_workers=0,
                                                                                                        shuffle=False)
            self.orig_class = 10
        elif self.dataset == "cifar100":
            self.client_dataloader, self.mem_trainloader, self.mem_testloader = get_cifar100_trainloader(batch_size=self.batch_size,
                                                                                                         num_workers=0,
                                                                                                         shuffle=True,
                                                                                                         num_client=actual_num_users,
                                                                                                         collude_use_public=self.collude_use_public,
                                                                                                         data_portion=self.dataset_portion, noniid_ratio = self.noniid_ratio)
            self.pub_dataloader, self.nomem_trainloader, self.nomem_testloader = get_cifar100_testloader(batch_size=self.batch_size,
                                                                                                         num_workers=0,
                                                                                                         shuffle=False)
            self.orig_class = 100
        elif self.dataset == "tinyimagenet":
            self.client_dataloader, self.pub_dataloader = get_tinyimagenet_bothloader(batch_size=self.batch_size, 
                                                                                num_workers=0,
                                                                                shuffle=True,
                                                                                num_client=actual_num_users,
                                                                                collude_use_public=self.collude_use_public)
            self.orig_class = 200
        elif self.dataset == "imagenette":
            self.client_dataloader, self.mem_trainloader, self.mem_testloader = get_imagenette_trainloader(batch_size=self.batch_size,
                                                                                                         num_workers=0,
                                                                                                         shuffle=True,
                                                                                                         num_client=actual_num_users,
                                                                                                         collude_use_public=self.collude_use_public,
                                                                                                         data_portion=self.dataset_portion, noniid_ratio = self.noniid_ratio,
                                                                                                         img_size=self.img_size)
            self.pub_dataloader, self.nomem_trainloader, self.nomem_testloader = get_imagenette_testloader(batch_size=self.batch_size,
                                                                                                         num_workers=0,
                                                                                                         shuffle=False,
                                                                                                         img_size=self.img_size)
            self.orig_class = 10
        else:
            raise ("Dataset {} is not supported!".format(self.dataset))
        self.num_class = self.orig_class
        self.num_batches = len(self.client_dataloader[0])
        print("Total number of batches per epoch for each client is ", self.num_batches)
        self.logger.debug("Dataset: {} ({} classes), img_size {}, {} train images/client, {} batches/client, {} test images".format(
            self.dataset, self.num_class, self.img_size, len(self.client_dataloader[0].dataset),
            self.num_batches, len(self.pub_dataloader.dataset)))

        self.model = None

        self.initialize_different = False
        if arch == "CifarResNet18":
            model = CifarResNet18(cutting_layer, self.logger, num_client=self.num_client, num_class=self.num_class,
                             initialize_different=self.initialize_different, input_size=self.img_size)
        else:
            raise ValueError("No such architecture: {} (supported: ResNet18)".format(arch))
        self.model = model

        self.f = model.local_list[0]
        if self.num_client > 1:
            self.c = model.local_list[1]
        self.f_tail = model.cloud
        self.classifier = model.classifier
        self.f.to(self.device)
        self.f_tail.to(self.device)
        self.classifier.to(self.device) 
        self.params = list(self.f_tail.parameters()) + list(self.classifier.parameters()) # server-side parameters
        self.local_params = [] # parameters of the local model for ech client
        if cutting_layer > 0:
            self.local_params.append(self.f.parameters())
            for i in range(1, self.num_client):
                self.model.local_list[i].to(self.device)
                self.local_params.append(self.model.local_list[i].parameters())

        # setup optimizers
        self.optimizer = torch.optim.SGD(self.params, lr=self.lr, momentum=0.9, weight_decay=5e-4)
        milestones = [60, 120, 160]
        if self.client_sample_ratio < 1.0:
            multiplier = 1/self.client_sample_ratio
            for i in range(len(milestones)):
                milestones[i] = int(milestones[i] * multiplier) # so that the lr drops after milestones[i] epochs on full data, not only on the participating clients
        
        self.local_optimizer_list = [] # optimizers for local client models
        self.train_local_scheduler_list = []
        self.warmup_local_scheduler_list = []

        for i in range(len(self.local_params)):
            self.local_optimizer_list.append(torch.optim.SGD(list(self.local_params[i]), lr=self.local_lr, momentum=0.9, weight_decay=5e-4))
            self.train_local_scheduler_list.append(torch.optim.lr_scheduler.MultiStepLR(self.local_optimizer_list[i], milestones=milestones,
                                                                    gamma=0.2))  # learning rate decay
            self.warmup_local_scheduler_list.append(WarmUpLR(self.local_optimizer_list[i], self.num_batches * self.warm))

        self.train_scheduler = torch.optim.lr_scheduler.MultiStepLR(self.optimizer, milestones=milestones,
                                                                    gamma=0.2)  # learning rate decay
        self.warmup_scheduler = WarmUpLR(self.optimizer, self.num_batches * self.warm)
        
            
    def optimizer_step(self, set_client = False, client_id = 0):
        for p in self.params:                     # server-side layers + classifier only
            if p.grad is not None:
                p.grad.div_(self.num_client)
        self.optimizer.step()
        if set_client and len(self.local_optimizer_list) > client_id:
            self.local_optimizer_list[client_id].step()
        else:
            for i in range(len(self.local_optimizer_list)):
                self.local_optimizer_list[i].step()

    def optimizer_zero_grad(self):
        self.optimizer.zero_grad()
        for i in range(len(self.local_optimizer_list)):
            self.local_optimizer_list[i].zero_grad()

    def scheduler_step(self, epoch = 0, warmup = False):
        if warmup:
            self.warmup_scheduler.step()
            for i in range(len(self.warmup_local_scheduler_list)):
                self.warmup_local_scheduler_list[i].step()
        else:
            self.train_scheduler.step(epoch)
            for i in range(len(self.train_local_scheduler_list)):
                self.train_local_scheduler_list[i].step(epoch)

    def pool_and_classify(self, output):
        output = F.adaptive_avg_pool2d(output, 1)
        output = output.view(output.size(0), -1)
        return self.classifier(output)


    '''Main training function, the communication between client/server is implicit to keep a fast training speed'''
    def train_target_step(self, x_private, label_private, client_id=0):
        self.f_tail.train()
        self.classifier.train()
        self.model.local_list[client_id].train() 
        x_private = x_private.to(self.device)
        label_private = label_private.to(self.device)

        # Final Prediction Logits (complete forward pass)
        if client_id == 0:
            z_private = self.f(x_private)
        elif client_id == 1:
            z_private = self.c(x_private)
        else:
            z_private = self.model.local_list[client_id](x_private)



        output = self.f_tail(z_private)
        output = self.pool_and_classify(output) 

        criterion = torch.nn.CrossEntropyLoss()

        f_loss = criterion(output, label_private)

        total_loss = f_loss    

        total_loss.backward()

        prec1 = accuracy(output.detach(), label_private)[0]   
        total_losses = total_loss.detach().cpu().numpy() # inhereted from ressfl code; loss + defence loss
        f_losses = f_loss.detach().cpu().numpy()
        del total_loss, f_loss

        return total_losses, f_losses, prec1.item()  

    # Main function for validation accuracy, is also used to get statistics
    def validate_target(self, client_id=0): #tests one client's model on the test set; called once per client per epoch
       # evaluation on the complete test set
        # batch_time = AverageMeter()
        losses = AverageMeter()
        top1 = AverageMeter()
        val_loader = self.pub_dataloader

        # switch to evaluate mode
        if client_id == 0:
            self.f.eval()
        elif client_id == 1:
            self.c.eval()
        elif client_id > 1:
            self.model.local_list[client_id].eval()
        self.f_tail.eval()
        self.classifier.eval()
        criterion = nn.CrossEntropyLoss()

        activation_0 = {}

        for i, (input, target) in enumerate(val_loader):
            input = input.to(self.device)
            target = target.to(self.device)
            activation_0 = {}
            # compute output
            with torch.no_grad():

                output = self.model.local_list[client_id](input)
            
            with torch.no_grad():
                output = self.f_tail(output)
                output = self.pool_and_classify(output) 
                loss = criterion(output, target)


            
            output = output.float()
            loss = loss.float()

            # measure accuracy and record loss
            # prec1 = accuracy(output.data, target, compress_V4shadowlabel=self.V4shadowlabel, num_client=self.num_client)[0] #If V4shadowlabel is activated, add one extra step to process output back to orig_class
            prec1 = accuracy(output.data, target)[
                0]  # If V4shadowlabel is activated, add one extra step to process output back to orig_class
            losses.update(loss.item(), input.size(0))
            top1.update(prec1.item(), input.size(0))

                
        for name, param in self.model.local_list[client_id].named_parameters():
            self.writer.add_histogram("local_params/{}".format(name), param.clone().cpu().data.numpy(), 1)
        for name, param in self.model.cloud.named_parameters():
            self.writer.add_histogram("server_params/{}".format(name), param.clone().cpu().data.numpy(), 1)
        self.logger.debug(' * Prec@1 {top1.avg:.3f}'
                          .format(top1=top1))

        self.logger.debug('Test (client-{0}):\t'
                                          'Average Loss {loss.avg:.4f}\t'
                                          'Average Prec@1 {top1.avg:.3f}'.format(
                            client_id, loss=losses,
                            top1=top1))
        
        return top1.avg, losses.avg

    # auto complete model's name
    def infer_path_list(self, path_to_infer):
        split_list = path_to_infer.split("checkpoint_f")
        first_part = split_list[0]
        second_part = split_list[1]
        model_path_list = []
        for i in range(self.num_client):
            if i == 0:
                model_path_list.append(path_to_infer)
            elif i == 1:
                model_path_list.append(first_part + "checkpoint_c" + second_part)
            else:
                model_path_list.append(first_part + "checkpoint_local{}".format(i) + second_part)

        return model_path_list

    # resume all client and server model from checkpoint
    def resume(self, model_path_f=None):
        if model_path_f is None:
            try:
                checkpoint = torch.load(self.save_dir + "checkpoint_f_{}.tar".format(self.n_epochs),map_location=self.device)
                model_path_list = self.infer_path_list(self.save_dir + "checkpoint_f_{}.tar".format(self.n_epochs))
            except:
                print("No valid Checkpoint Found!")
                return
        else:
            model_path_list = self.infer_path_list(model_path_f)

        for i in range(self.num_client):
            print("load client {}'s local".format(i))
            checkpoint_i = torch.load(model_path_list[i],map_location=self.device)
            self.model.local_list[i].to(self.device)
            self.model.local_list[i].load_state_dict(checkpoint_i, strict = False)

        try:
            self.call_resume = True
            print("load cloud")
            checkpoint = torch.load(self.save_dir + "checkpoint_cloud_{}.tar".format(self.n_epochs),map_location=self.device)
            self.f_tail.to(self.device)
            self.f_tail.load_state_dict(checkpoint, strict = False)
            print("load classifier")
            checkpoint = torch.load(self.save_dir + "checkpoint_classifier_{}.tar".format(self.n_epochs), map_location=self.device)
            self.classifier.to(self.device)
            self.classifier.load_state_dict(checkpoint, strict = False)
        except:
            print("might be old style saving, load entire model")
            checkpoint = torch.load(model_path_f, map_location=self.device)
            self.model.to(self.device)
            self.model.load_state_dict(checkpoint, strict = False)
            self.call_resume = True
            self.f = self.model.local
            self.f.to(self.device)
            self.f_tail = self.model.cloud
            self.f_tail.to(self.device)
            self.classifier = self.model.classifier
            self.classifier.to(self.device)
    
    # client-side model sync
    def sync_client(self):
        # update global weights
        global_weights = average_weights(self.model.local_list)

        # update global weights
        for i in range(self.num_client):
            self.model.local_list[i].load_state_dict(global_weights)



    # Main function for controlling training and testing, soul of ResSFL
    def __call__(self, log_frequency=500, verbose=False, progress_bar=True):
        self.logger.debug("Model's smashed-data size is {}".format(str(self.model.get_smashed_data_size())))
        best_avg_accu = 0.0
        if not self.call_resume:
            LOG = np.zeros((self.n_epochs * self.num_batches, self.num_client))
            client_iterator_list = []
            for client_id in range(self.num_client):
                client_iterator_list.append(iter(self.client_dataloader[client_id]))

            self.logger.debug("Real Train Phase: done by all clients, for total {} epochs".format(self.n_epochs))

            if self.save_more_checkpoints:
                epoch_save_list = [1, 2 ,5 ,10 ,20 ,50 ,100]
            else:
                epoch_save_list = []
            
            #Main Training
            for epoch in range(1, self.n_epochs+1):
                if epoch > self.warm:
                    self.scheduler_step(epoch)
                
                if self.client_sample_ratio  == 1.0:
                    idxs_users = range(self.num_client)
                else:
                    idxs_users = np.random.choice(range(self.actual_num_users), self.num_client, replace=False) # 10 out of 1000
                
                client_iterator_list = []
                for client_id in range(self.num_client):
                    client_iterator_list.append(iter(self.client_dataloader[idxs_users[client_id]]))

                train_loss_meters = [AverageMeter() for _ in range(self.num_client)]
                train_acc_meters = [AverageMeter() for _ in range(self.num_client)]

                self.logger.debug("Train in {} style".format(self.scheme))
                if self.scheme == "V1_epoch":
                    for batch in range(self.num_batches):

                        self.optimizer_zero_grad()

                        # shuffle_client_list = range(self.num_client)
                        for client_id in range(self.num_client):
                            # Get data

                            try:
                                images, labels = next(client_iterator_list[client_id])
                                if images.size(0) != self.batch_size:
                                    client_iterator_list[client_id] = iter(self.client_dataloader[idxs_users[client_id]])
                                    images, labels = next(client_iterator_list[client_id])
                            except StopIteration:
                                client_iterator_list[client_id] = iter(self.client_dataloader[idxs_users[client_id]])
                                images, labels = next(client_iterator_list[client_id])

                            
                            # Train step (client/server) - gradients accumulate across clients
                            train_loss, f_loss, prec1   = self.train_target_step(images, labels, client_id)
                            train_loss_meters[client_id].update(f_loss, images.size(0))
                            train_acc_meters[client_id].update(prec1, images.size(0))

        
                        self.optimizer_step()
                else:
                        raise ValueError("Only SFL V1 (V1_epoch) supported, got {}".format(self.scheme))  
                if verbose:
                    for client_id in range(self.num_client):
                        self.logger.debug("Train (client-{}) epoch [{}/{}]:\tLoss {:.4f}\tPrec@1 {:.3f}".format(
                            client_id, epoch, self.n_epochs,
                            train_loss_meters[client_id].avg, train_acc_meters[client_id].avg))
                    self.logger.debug("Train (all clients) epoch [{}/{}]:\tLoss {:.4f}\tPrec@1 {:.3f}".format(
                    epoch, self.n_epochs,
                    sum(m.avg for m in train_loss_meters) / self.num_client,
                    sum(m.avg for m in train_acc_meters) / self.num_client))

                # V1 synchronization (end of epoch)
                if self.scheme == "V1_epoch":
                    self.sync_client()

                # Step the warmup scheduler
                if epoch <= self.warm:
                    self.scheduler_step(warmup=True)


                # Validate and get average accu among clients
                avg_accu = 0
                for client_id in range(self.num_client):
                    accu, loss = self.validate_target(client_id=client_id)
                    avg_accu += accu
                avg_accu = avg_accu / self.num_client

                # Save the best model
                if avg_accu > best_avg_accu:
                    self.save_model(epoch, is_best=True)
                    best_avg_accu = avg_accu

                # Save Model regularly
                if epoch % 50 == 0 or epoch == self.n_epochs or epoch in epoch_save_list:  # save model
                    self.save_model(epoch)

        if not self.call_resume:
            self.logger.debug("Best Average Validation Accuracy is {}".format(best_avg_accu))
        else:
            LOG = None
            avg_accu = 0
            
            accu, loss = self.validate_target(client_id=0) # happens after client-side model averaging, all client the same
            self.logger.debug("Best Average Validation Accuracy is {}".format(accu))
        return LOG

    def save_model(self, epoch, is_best=False):
        if is_best:
            epoch = "best"

        torch.save(self.f.state_dict(), self.save_dir + 'checkpoint_f_{}.tar'.format(epoch))
        if self.num_client > 1:
            torch.save(self.c.state_dict(), self.save_dir + 'checkpoint_c_{}.tar'.format(epoch))
        torch.save(self.f_tail.state_dict(), self.save_dir + 'checkpoint_cloud_{}.tar'.format(epoch))
        torch.save(self.classifier.state_dict(), self.save_dir + 'checkpoint_classifier_{}.tar'.format(epoch))
        if self.num_client > 2:
            for i in range(2, self.num_client):
                torch.save(self.model.local_list[i].state_dict(),
                            self.save_dir + 'checkpoint_local{}_{}.tar'.format(i, epoch))


    # generate activation and image pair for training the attacker's inversion model
    def gen_ir(self, val_single_loader, local_model, img_folder="./tmp", intermed_reps_folder="./tmp", all_label=True,
               select_label=0, attack_from_later_layer=-1, attack_option = "MIA"):
        """
        Generate (Raw Input - Intermediate Representation) Pair for Training of the AutoEncoder
        """

        # switch to evaluate mode
        local_model.eval()
        file_id = 0
        for i, (input, target) in enumerate(val_single_loader):
            # input = input.cuda(async=True)
            input = input.to(self.device)
            target = target.item()
            if not all_label:
                if target != select_label:
                    continue

            img_folder = os.path.abspath(img_folder)
            intermed_reps_folder = os.path.abspath(intermed_reps_folder)
            if not os.path.isdir(intermed_reps_folder):
                os.makedirs(intermed_reps_folder)
            if not os.path.isdir(img_folder):
                os.makedirs(img_folder)

            # compute output
            with torch.no_grad():
                ir = local_model(input)
            
            
            if attack_from_later_layer > -1 :
                self.model.cloud.eval()

                activation_4 = {}

                with torch.no_grad():
                    activation_4 = {}
                    count = 0
                    for name, m in self.model.cloud.named_modules():
                        if attack_from_later_layer == count:
                            valid_key = "ACT-{}".format(name)
                            break
                        count += 1
                    output = self.model.cloud(ir)
                try:
                    ir = activation_4[valid_key]
                except:
                    print("cannot attack from later layer, server-side model is empty or does not have enough layers")
            ir = ir.float()

            if "truncate" in attack_option:
                try:
                    percentage_left = int(attack_option.split("truncate")[1])
                except:
                    print("auto extract percentage fail. Use default percentage_left = 20")
                    percentage_left = 20
                ir = prune_top_n_percent_left(ir, percentage_left)

            inp_img_path = "{}/{}.jpg".format(img_folder, file_id)
            out_tensor_path = "{}/{}.pt".format(intermed_reps_folder, file_id)
            
            input = denormalize(input, self.dataset)
            save_image(input, inp_img_path)
            torch.save(ir.cpu(), out_tensor_path)
            file_id += 1
        print("Overall size of Training/Validation Datset for AE is {}: {}".format(int(file_id * 0.9),
                                                                                   int(file_id * 0.1)))



    # Main function to do Model Inversion attack, we support model-based ("MIA") and optimization-based ("MIA_mf")
    def MIA_attack(self, num_epochs, attack_option="MIA", collude_client=1, target_client=0,
                   loss_type="MSE", attack_from_later_layer=-1, MIA_optimizer = "Adam", MIA_lr = 1e-3):
        attack_option = attack_option
        MIA_optimizer = MIA_optimizer
        MIA_lr = MIA_lr
        attack_batchsize = 32
        attack_num_epochs = num_epochs
        model_log_file = self.save_dir + '/{}_attack_{}_{}.log'.format(attack_option, collude_client, target_client)
        logger = setup_logger('{}_{}to{}_attack_logger'.format(str(self.save_dir), collude_client, target_client),
                              model_log_file, level=logging.DEBUG)
        # pass
        image_data_dir = self.save_dir + "/img"
        tensor_data_dir = self.save_dir + "/img"

        # Clear content of image_data_dir/tensor_data_dir
        if os.path.isdir(image_data_dir):
            rmtree(image_data_dir)
        if os.path.isdir(tensor_data_dir):
            rmtree(tensor_data_dir)

        if self.dataset == "cifar100":
            val_single_loader, _, _ = get_cifar100_testloader(batch_size=1, num_workers=0, shuffle=False)
        elif self.dataset == "cifar10":
            val_single_loader, _, _ = get_cifar10_testloader(batch_size=1, num_workers=0, shuffle=False)
        elif self.dataset == "tinyimagenet":
            _, val_single_loader = get_tinyimagenet_bothloader(batch_size=1, num_workers=0, shuffle=False)
        elif self.dataset == "imagenette":
            imagenet_val_loader, _, _ = get_imagenette_testloader(batch_size=1, num_workers=0, shuffle=False, img_size=self.img_size)
            g = torch.Generator().manual_seed(0)   # same 10k val images for every run/seed
            idx = torch.randperm(len(imagenet_val_loader.dataset), generator=g)[:10000].tolist() 
            val_single_loader = torch.utils.data.DataLoader(torch.utils.data.Subset(imagenet_val_loader.dataset, idx),
                                                            batch_size=1, shuffle=False, num_workers=0)

        attack_path = self.save_dir + '/{}_attack_{}to{}'.format(attack_option, collude_client, target_client)
        if not os.path.isdir(attack_path):
            os.makedirs(attack_path)
            os.makedirs(attack_path + "/train")
            os.makedirs(attack_path + "/test")
            os.makedirs(attack_path + "/tensorboard")
            os.makedirs(attack_path + "/sourcecode")
        train_output_path = "{}/train".format(attack_path)
        test_output_path = "{}/test".format(attack_path)
        tensorboard_path = "{}/tensorboard/".format(attack_path)
        model_path = "{}/model.pt".format(attack_path)
        path_dict = {"model_path": model_path, "train_output_path": train_output_path,
                     "test_output_path": test_output_path, "tensorboard_path": tensorboard_path}

        if ("MIA" in attack_option) and ("MIA_mf" not in attack_option):
            logger.debug("Generating IR ...... (may take a while)")

            self.gen_ir(val_single_loader, self.model.local_list[collude_client], image_data_dir, tensor_data_dir,
                    attack_from_later_layer=attack_from_later_layer, attack_option = attack_option)
            
            for filename in os.listdir(tensor_data_dir):
                if ".pt" in filename:
                    sampled_tensor = torch.load(tensor_data_dir + "/" + filename, map_location=self.device)
                    input_nc = sampled_tensor.size()[1]
                    try:
                        input_dim = sampled_tensor.size()[2]
                    except:
                        print("Extract input dimension fialed, set to 0")
                        input_dim = 0
                    break

            if self.gan_AE_type == "custom":
                decoder = architectures.custom_AE(input_nc=input_nc, output_nc=3, input_dim=input_dim, output_dim=self.img_size,
                                                  activation=self.gan_AE_activation).to(self.device)
            elif "conv_normN" in self.gan_AE_type:
                try:
                    afterfix = self.gan_AE_type.split("conv_normN")[1]
                    N = int(afterfix.split("C")[0])
                    internal_C = int(afterfix.split("C")[1])
                except:
                    print("auto extract N from conv_normN failed, set N to default 2")
                    N = 0
                    internal_C = 64
                decoder = architectures.conv_normN_AE(N = N, internal_nc = internal_C, input_nc=input_nc, output_nc=3,
                                                            input_dim=input_dim, output_dim=self.img_size,
                                                            activation=self.gan_AE_activation).to(self.device)

            elif "res_normN" in self.gan_AE_type:
                try:
                    afterfix = self.gan_AE_type.split("res_normN")[1]
                    N = int(afterfix.split("C")[0])
                    internal_C = int(afterfix.split("C")[1])
                except:
                    print("auto extract N from res_normN failed, set N to default 2")
                    N = 0
                    internal_C = 64
                decoder = architectures.res_normN_AE(N = N, internal_nc = internal_C, input_nc=input_nc, output_nc=3,
                                                            input_dim=input_dim, output_dim=self.img_size,
                                                            activation=self.gan_AE_activation).to(self.device)
            
            else:
                raise ("No such GAN AE type.")

            if self.measure_option:
                noise_input = torch.randn([1, input_nc, input_dim, input_dim])
                device = next(decoder.parameters()).device
                noise_input = noise_input.to(device)
                macs, num_param = profile(decoder, inputs=(noise_input,))
                self.logger.debug(
                    "{} Decoder Model's Mac and Param are {} and {}".format(self.gan_AE_type, macs, num_param))
                
                
            '''Setting attacker's learning algorithm'''
            # optimizer = torch.optim.Adam(decoder.parameters(), lr=1e-3)
            if MIA_optimizer == "Adam":
                optimizer = torch.optim.Adam(decoder.parameters(), lr=MIA_lr)
            elif MIA_optimizer == "SGD":
                optimizer = torch.optim.SGD(decoder.parameters(), lr=MIA_lr)
            else:
                raise("MIA optimizer {} is not supported!".format(MIA_optimizer))
            # Construct a dataset for training the decoder
            trainloader, testloader = apply_transform(attack_batchsize, image_data_dir, tensor_data_dir)

            # Do real test on target's client activation (and test with target's client ground-truth.)
            sp_testloader = apply_transform_test(1, self.save_dir + "/save_activation_client_{}_epoch_{}".format(
                target_client, self.n_epochs), self.save_dir + "/save_activation_client_{}_epoch_{}".format(target_client,
                                                                                                          self.n_epochs))

            # Perform Input Extraction Attack
            self.attack(attack_num_epochs, decoder, optimizer, trainloader, testloader, logger, path_dict,
                        attack_batchsize, loss_type=loss_type)

            
            # malicious_option = True if "local_plus_sampler" in args.MA_fashion else False
            mse_score, ssim_score, psnr_score, fid_score  = self.test_attack(attack_num_epochs, decoder, sp_testloader, logger,
                                                                 path_dict, attack_batchsize,
                                                                 num_classes=self.num_class)

            # Clear content of image_data_dir/tensor_data_dir
            if os.path.isdir(image_data_dir):
                rmtree(image_data_dir)
            if os.path.isdir(tensor_data_dir):
                rmtree(tensor_data_dir)
            return mse_score, ssim_score, psnr_score, fid_score 
        
        
    # This function means performing training of the attacker's inversion model
    def attack(self, num_epochs, decoder, optimizer, trainloader, testloader, logger, path_dict, batch_size,
               loss_type="MSE"):
        round_ = 0
        min_val_loss = 999.
        max_val_loss = 0.
        train_output_freq = 10

        # Optimize based on MSE distance
        if loss_type == "MSE":
            criterion = nn.MSELoss()
        elif loss_type == "SSIM":
            criterion = pytorch_ssim.SSIM()
        elif loss_type == "PSNR":
            criterion = None
        else:
            raise ("No such loss in self.attack")
        device = next(decoder.parameters()).device
        decoder.train()

        for epoch in range(round_ * num_epochs, (round_ + 1) * num_epochs):
            train_losses = AverageMeter() # so that .avg is the avg of the epoch
            val_losses = AverageMeter()

            for num, data in enumerate(trainloader, 1):
                img, ir = data
                img, ir = img.type(torch.FloatTensor), ir.type(torch.FloatTensor)
                img, ir = Variable(img).to(device), Variable(ir).to(device)
                
                output = decoder(ir)

                if loss_type == "MSE":
                    reconstruction_loss = criterion(output, img)
                elif loss_type == "SSIM":
                    reconstruction_loss = -criterion(output, img)
                elif loss_type == "PSNR":
                    reconstruction_loss = -1 / 10 * get_PSNR(img, output)
                else:
                    raise ("No such loss in self.attack")
                train_loss = reconstruction_loss

                optimizer.zero_grad()
                train_loss.backward()
                optimizer.step()

                train_losses.update(train_loss.item(), ir.size(0))

            if (epoch + 1) % train_output_freq == 0:
                save_images(img, output, epoch, path_dict["train_output_path"], offset=0, batch_size=batch_size)

            for num, data in enumerate(testloader, 1):
                img, ir = data

                img, ir = img.type(torch.FloatTensor), ir.type(torch.FloatTensor)
                img, ir = Variable(img).to(device), Variable(ir).to(device)

                output = decoder(ir)

                reconstruction_loss = criterion(output, img)
                val_loss = reconstruction_loss

                if loss_type == "MSE" and val_loss < min_val_loss:
                    min_val_loss = val_loss
                    torch.save(decoder.state_dict(), path_dict["model_path"])
                elif loss_type == "SSIM" and val_loss > max_val_loss:
                    max_val_loss = val_loss
                    torch.save(decoder.state_dict(), path_dict["model_path"])
                elif loss_type == "PSNR" and val_loss > max_val_loss:
                    max_val_loss = val_loss
                    torch.save(decoder.state_dict(), path_dict["model_path"])
                val_losses.update(val_loss.item(), ir.size(0))

            logger.debug(
                "epoch [{}/{}], avg train_loss {:.4f}, avg val_loss {:.4f}".format(
                    epoch + 1, num_epochs, train_losses.avg, val_losses.avg))

        if loss_type == "MSE":
            logger.debug("Average Validation MSE (last epoch) is {:.4f}".format(val_losses.avg))
        elif loss_type == "SSIM":
            logger.debug("Average Validation SSIM (last epoch) is {:.4f}".format(val_losses.avg))
        elif loss_type == "PSNR":
            logger.debug("Average Validation PSNR (last epoch) is {:.4f}".format(val_losses.avg))

    # This function means testing of the attacker's inversion model
    def test_attack(self, num_epochs, decoder, sp_testloader, logger, path_dict, batch_size, num_classes=10,
                    select_label=0):
        device = next(decoder.parameters()).device
        # print("Load the best Decoder Model...")
        new_state_dict = torch.load(path_dict["model_path"], map_location=self.device)
        decoder.load_state_dict(new_state_dict)
        decoder.eval()
        # test_losses = []
        all_test_losses = AverageMeter()
        ssim_test_losses = AverageMeter()
        psnr_test_losses = AverageMeter()
        ssim_loss = pytorch_ssim.SSIM()
        fid = FrechetInceptionDistance(feature=2048, normalize=True)
        n_images = 0

        criterion = nn.MSELoss()

        for num, data in enumerate(sp_testloader, 1):
            img, ir, label = data

            img, ir = img.type(torch.FloatTensor), ir.type(torch.FloatTensor)
            img, ir = Variable(img).to(device), Variable(ir).to(device)
            output_imgs = decoder(ir)
            reconstruction_loss = criterion(output_imgs, img)
            ssim_loss_val = ssim_loss(output_imgs, img)
            psnr_loss_val = get_PSNR(img, output_imgs)
            all_test_losses.update(reconstruction_loss.item(), ir.size(0))
            ssim_test_losses.update(ssim_loss_val.item(), ir.size(0))
            psnr_test_losses.update(psnr_loss_val.item(), ir.size(0))
            fid.update(img.detach().cpu().clamp(0, 1), real=True)            
            fid.update(output_imgs.detach().cpu().clamp(0, 1), real=False)   
            n_images += ir.size(0) 
            save_images(img, output_imgs, num_epochs, path_dict["test_output_path"], offset=num, batch_size=batch_size)

        fid_score = fid.compute().item() 

        logger.debug(
            "MSE Loss on ALL Image is {:.4f} (Real Attack Results on the Target Client)".format(all_test_losses.avg))
        logger.debug(
            "SSIM Loss on ALL Image is {:.4f} (Real Attack Results on the Target Client)".format(ssim_test_losses.avg))
        logger.debug(
            "PSNR Loss on ALL Image is {:.4f} (Real Attack Results on the Target Client)".format(psnr_test_losses.avg))
        logger.debug( 
            "FID on ALL Image is {:.4f} ({} reconstructions vs. {} originals, Inception pool3 2048) "
            "(Real Attack Results on the Target Client)".format(fid_score, n_images, n_images))
        return all_test_losses.avg, ssim_test_losses.avg, psnr_test_losses.avg, fid_score

    #Generate test set for MIA decoder
    def save_image_act_pair(self, input, target, client_id, epoch, attack_from_later_layer=-1, attack_option = "MIA"):
        """
            Run one train epoch
        """
        path_dir = os.path.join(self.save_dir, 'save_activation_client_{}_epoch_{}'.format(client_id, epoch))
        if not os.path.isdir(path_dir):
            os.makedirs(path_dir)
        else:
            rmtree(path_dir)
            os.makedirs(path_dir)
        input = input.to(self.device)

        for j in range(input.size(0)):
            img = input[None, j, :, :, :]
            label = target[None, j]
            with torch.no_grad():
                if client_id == 0:
                    self.f.eval()
                    save_activation = self.f(img)
                elif client_id == 1:
                    self.c.eval()
                    save_activation = self.c(img)
                elif client_id > 1:
                    self.model.local_list[client_id].eval()
                    save_activation = self.model.local_list[client_id](img)
                

            if attack_from_later_layer > -1:
                self.model.cloud.eval()

                activation_3 = {}

                def get_activation_3(name):
                    def hook(model, input, output):
                        activation_3[name] = output.detach()

                    return hook

                with torch.no_grad():
                    activation_3 = {}
                    count = 0
                    for name, m in self.model.cloud.named_modules():
                        if attack_from_later_layer == count:
                            valid_key = "ACT-{}".format(name)
                            break
                        count += 1
                    output = self.model.cloud(save_activation)
                try:
                    save_activation = activation_3[valid_key]
                except:
                    print("cannot attack from later layer, server-side model is empty or does not have enough layers")

            img = denormalize(img, self.dataset)
                
            if "truncate" in attack_option:
                save_activation = prune_top_n_percent_left(save_activation)
            
            save_activation = save_activation.float()
            
            save_image(img, os.path.join(path_dir, "{}.jpg".format(j)))
            torch.save(save_activation.cpu(), os.path.join(path_dir, "{}.pt".format(j)))
            torch.save(label.cpu(), os.path.join(path_dir, "{}.label".format(j)))