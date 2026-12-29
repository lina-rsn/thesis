##################################################################################
#
# serves for the replication of the FSL paper
# entry point for training
# based on https://github.com/HEECMA-BU/FSL/blob/main/learner_script.py
#
##################################################################################
#
# CHANGES FROM THE ORIGINAL SCRIPT:
# CHANGED: config import -> local config.py (the original config imports the PySyft training scripts;
#          the local one imports the PyTorch script that builds ResNet-18)
# everything else is unchanged
# REMOVED: code for not used datasets
##################################################################################
import torch
import random
# CHANGED: was  from FSL_algorithm.resources.config import Config as constant
from Config import Config as constant
from upload_CIFAR10 import uploadCIFAR10
import sys

def main():
   config = {}
   for idx in range(3, len(sys.argv)):
      if idx%2 == 0:
         continue
      if sys.argv[idx] == "CUTS":
         config[sys.argv[idx]] = [0, int(sys.argv[idx+1])]
      else:
         config[sys.argv[idx]] = sys.argv[idx+1]
   constant.load_config(config)
   # print(constant)

# # =========================
# # adding config's
#    constant.CUTS=[0,4]
# # =========================

   print("Is cuda available? " + str(torch.cuda.is_available()))
   device = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available()
                      else "cpu")

   print(sys.argv)
   
   if sys.argv[1] == 'cifar10':
      torch.manual_seed(constant.SEED)
      if constant.DATA_DIST == 'diffDistrmodel1':
         trainloader0, trainloader1, valloader, valloader0, valloader1 = uploadCIFAR10(random.seed(constant.SEED), device, constant.BATCH_SIZE, constant.DATA_DIST)
         dataloaders = {'train': [trainloader0, trainloader1], 'val': [valloader, valloader0, valloader1]}
      else:
         if constant.DATA_DIST == 'diffDistrmodel3':
            trainloader, trainloader1, valloader = uploadCIFAR10(random.seed(constant.SEED), device, constant.BATCH_SIZE, constant.DATA_DIST)
            dataloaders = {'train': [trainloader, trainloader1], 'val': [valloader]}
         else:
            trainloader, valloader = uploadCIFAR10(random.seed(constant.SEED), device, constant.BATCH_SIZE, constant.DATA_DIST)
            dataloaders = {'train': [trainloader], 'val': [valloader]}
   
   print('start')
   models = constant.MODELS
   for i, model in enumerate(models):
      print(i, model)
      model.run_model(device, dataloaders, sys.argv[1], constant)



# Execute main
if __name__=="__main__":
   main()