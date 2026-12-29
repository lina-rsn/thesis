##################################################################################
#
# serves for the replication of the FSL paper
# entry point for the attack: trains the attacker's autoencoder and evaluation classifier,
# decodes the saved activations and counts correctly classified reconstructions
# based on https://github.com/HEECMA-BU/FSL/blob/main/attack_script.py
#
# usage:   python3 attack_script.py <cut> <gpu> [epoch] [intermediate dir]
#
##################################################################################
#
# CHANGES FROM THE ORIGINAL SCRIPT:
# CHANGED: config import -> local config.py (the original config imports the PySyft training scripts)
# ADDED:   constant._update_wd() after the CUTS override (the local config derives WD from CUTS;
#          the original config had WD as a fixed string)
# everything else is unchanged; the ResNet-18 attack is selected inside lenetAttack via MODEL = 'resnet18'
##################################################################################

from upload_CIFAR10 import uploadCIFAR10
from uploadCIFAR100 import uploadCIFAR100
from pathlib import Path
import os
import logging
import random
import torch
from torchvision.utils import save_image
import resnet18_attack

from Config import Config as constant
import sys
def setup_logger(name, log_file):

    handler = logging.FileHandler(log_file)
    formatter = logging.Formatter('%(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)

    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.addHandler(handler)

    return logger

if len(sys.argv) >= 2:
    constant.CUTS=[0,int(sys.argv[1])]
if len(sys.argv) >= 5:
    constant.INTERMEDIATE_DATA_DIR=sys.argv[4]
# ADDED: WD contains the cut index, so it has to be rebuilt after CUTS is overridden
constant._update_wd()

wd = constant.WD
Path(wd).mkdir(parents=True, exist_ok=True)

logs_dirpath = wd+'/logs/attack_'+constant.INTERMEDIATE_DATA_DIR+"/"
Path(logs_dirpath).mkdir(parents=True, exist_ok=True)

attacker_reconstruction_dir = wd+'/reconstrucion/attacker_'+constant.INTERMEDIATE_DATA_DIR
Path(attacker_reconstruction_dir).mkdir(parents=True, exist_ok=True)

# log_filename_idx = 1
# while os.path.isfile(logs_dirpath+str(log_filename_idx)+'.log'):
#     log_filename_idx = log_filename_idx+1
# logger = setup_logger(str(log_filename_idx), logs_dirpath+str(log_filename_idx)+'.log')
# logger.debug("working_dir: " + wd)

label_dirname =     wd+'/labels/'+constant.INTERMEDIATE_DATA_DIR
input_dirname =     wd+'/intermediate/'+constant.INTERMEDIATE_DATA_DIR
output_dir_name =   wd+'/reconstrucion/'+constant.INTERMEDIATE_DATA_DIR
source_dirname =    wd+'/source/'+constant.INTERMEDIATE_DATA_DIR
Path(output_dir_name).mkdir(parents=True, exist_ok=True)

print("Is cuda available? " + str(torch.cuda.is_available()))
device = torch.device('cuda:'+sys.argv[2] if torch.cuda.is_available() else 'cpu')
if constant.data == 'cifar10':
    trainloader_, valloader_ = uploadCIFAR10(random.seed(constant.SEED), device, constant.BATCH_SIZE, constant.DATA_DIST)
    trainloader, valloader = uploadCIFAR100(random.seed(constant.SEED), device, constant.BATCH_SIZE)

dataloaders_ = {'train': trainloader_, 'val': valloader_}
dataloaders = {'train': trainloader, 'val': valloader}

from os import walk
equal_count_sum = 0
used_file_count = 0
(dirpath, dirname_l, filename_l) = next(walk(input_dirname))
# filename_l = []
trials = 10 # repeat attack

# for epoch_idx in range(constant.EPOCHS):
if len(sys.argv) >= 4:
    epoch_idx = int(sys.argv[3])
else:
    epoch_idx = constant.EPOCHS-1

# setup logger
log_filename_idx = 1
while os.path.isfile(logs_dirpath+"epoch_idx:"+str(epoch_idx)+"_"+str(log_filename_idx)+'.log'):
    log_filename_idx = log_filename_idx+1
logger = setup_logger(str(log_filename_idx), logs_dirpath+"epoch_idx:"+str(epoch_idx)+"_"+str(log_filename_idx)+'.log')
logger.debug("working_dir: " + wd)

print("trials: " + str(trials))
logger.debug("trials: " + str(trials))
mse_all, psnr_all = [], []  
for i in range(trials):
    logger.debug("trial_: "+str(i))
    model = resnet18_attack.train_autoencoder(dataloaders, logger, device, wd, constant)
    my_extended_model = resnet18_attack.train_my_extended_model(dataloaders_, logger, device, constant)
    for filename in filename_l:
        if str(epoch_idx) not in filename.split("_")[0]:
            continue
        print(input_dirname+filename)
        used_file_count = used_file_count+1
        intermediate = torch.load(input_dirname+filename, map_location=device)
        # print(intermediate)
        output = model.decoder(intermediate)
        pic = resnet18_attack.to_img(output.data, output.data.shape[2])
        save_image(pic, output_dir_name+filename+".png")

        # ADDED MSE / PSRN Calculation 
        source = torch.load(source_dirname+filename, map_location=device)
        mse_img = ((output.detach() - source) ** 2).flatten(1).mean(dim=1)          # [batch]
        psnr_img = 10 * torch.log10(1.0 / mse_img.clamp_min(1e-10))                 # [batch], in dB
        mse_all += mse_img.tolist()
        psnr_all += psnr_img.tolist()
        logger.debug("mse_trial_"+str(i)+"_with_"+filename+": "+str(mse_img.mean().item()))
        logger.debug("psnr_trial_"+str(i)+"_with_"+filename+": "+str(psnr_img.mean().item()))


        output = my_extended_model.forward(output)
        # print("output: " + output.argmax(dim=1, keepdim=True).flatten().tolist())
        output_in_list = output.argmax(dim=1, keepdim=True).flatten().tolist()
        logger.debug("output: " + " ".join(str(x) for x in output_in_list))

        label = torch.load(label_dirname+filename, map_location=device)
        label_in_list = label.flatten().tolist()
        logger.debug("label:  " + " ".join(str(x) for x in label_in_list))

        equal_count = len(torch.nonzero(output.argmax(dim=1, keepdim=True).flatten() == label.flatten(), as_tuple=False).flatten())
        # print("equal_count_trial_"+str(i)+"_with_"+filename+": "+str(equal_count))
        logger.debug("equal_count_trial_"+str(i)+"_with_"+filename+": "+str(equal_count))

        equal_count_sum = equal_count_sum + equal_count

print("equal_count_sum: " + str(equal_count_sum))
print("total_number_of_img: "+str(used_file_count*constant.BATCH_SIZE))
accuracy_ratio = equal_count_sum/(used_file_count*constant.BATCH_SIZE)  # (i+1) trials * 1875 batch count * 32 imgs per batch
print("accuracy_ratio: " + str(accuracy_ratio))

#ADDED
mean_mse = sum(mse_all) / len(mse_all)
mean_psnr = sum(psnr_all) / len(psnr_all)
print("mean_mse: " + str(mean_mse))
print("mean_psnr: " + str(mean_psnr))
logger.info("mean_mse: " + str(mean_mse))
logger.info("mean_psnr: " + str(mean_psnr))

logger.debug("equal_count_sum: " + str(equal_count_sum))
logger.debug("total_number_of_img: "+str((i+1)*used_file_count*constant.BATCH_SIZE))
logger.info("accuracy_ratio: " + str(accuracy_ratio))