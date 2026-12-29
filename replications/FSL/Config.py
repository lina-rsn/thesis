##################################################################################
#
# serves for the replication of the FSL paper
# configuration for learner_script.py (training) and the attack
# based on https://github.com/HEECMA-BU/FSL/blob/main/FSL_algorithm/resources/config.py
#
##################################################################################
#
# CHANGES FROM THE ORIGINAL SCRIPT:
# - imports only the plain-PyTorch training script(s); the original imported every model variant,
#   including the PySyft ones, so importing it required syft
# - removed settings of the parts that are not replicated (DP, distance correlation / progressive approach,
#   distributed setup, VPN): PARAM, K, LAMBDA, MAX_COUNTER
# - CLIENTS = 5
# - added MODEL, PRETRAINED, AVG_CLIENTS
# - CUTS adapted to the flat ResNet-18 
# - INTERMEDIATE_DATA_DIR = "Val/": the training script only saves validation activations
# - WD (attack working directory) is derived from the other settings, so it matches the folder run_model writes
# - load_config converts command-line values to the type of the default (the original kept them as strings)
##################################################################################
import os

# training script(s) to run -- module name = file name of your run_model script without .py
import fsl as fsl_avg

this_dir = os.path.dirname(os.path.realpath(__file__))
EXP_DIR = os.path.join(this_dir, 'exp')
os.makedirs(EXP_DIR, exist_ok=True)


class Config:
    # ------------------------------------------------------------------ what to run
    # training scripts run one after another by learner_script.py
    MODELS = [fsl_avg]

    # architecture: 'resnet18' (only one used so far)
    MODEL = 'resnet18'
    
    # ImageNet weights for ResNet-18 (all layers except the first conv and the final Linear).
    # Use the same value for training and attack, so victim and attacker start from the same point.
    PRETRAINED = True

    # True: client AND server parts averaged every epoch (SplitFed V1 style, folder suffix _CliSerAvg)
    # False: server parts only, as in the original FSL script (_SerAvg)
    AVG_CLIENTS = True

    # ------------------------------------------------------------------ data
    # dataset name
    data = 'cifar10'
    
    # data distribution: equDiff (IID, 1 train loader), diffDistrmodel1 (2 groups of classes, 3 val loaders),
    # diffDistrmodel3 (even / odd classes)
    DATA_DIST = "equDiff" # CHANGED to match the paper
    # batch size
    BATCH_SIZE = 32

    # ------------------------------------------------------------------ split federated learning
    # number of clients
    CLIENTS = 5
    MAXCLIENTS = 500
    # number of pieces the network is cut into (2 = client + server)
    THOR = 2
    # cut index: client = layers [0:CUTS[1]], server = rest. Useful values for ResNet-18 (32x32 input):
    #   3 -> after the stem    (64 x 32 x 32)      5 -> after layer1 (64 x 32 x 32)
    CUTS = [0, 3]

    # ------------------------------------------------------------------ training
    # number of epochs
    EPOCHS = 20
    # optimizer: "Adam" (AdamW) or anything else for SGD(lr=0.03)
    OPTIMIZER = "Adam"
    # learning rate
    LR = 0.00005
    # seed
    SEED = 41

    # ------------------------------------------------------------------ output
    # parent directory of all experiment folders
    PD = EXP_DIR

    # ------------------------------------------------------------------ attack
    # activations the attack reads: only validation activations are saved
    INTERMEDIATE_DATA_DIR = "Val/"
    # epoch whose saved activations are attacked (last epoch by default)
    attack_epoch = str(EPOCHS - 1)
    # epochs to train the attacker's autoencoder and evaluation classifier
    ATTACKER_EPOCHS = 10
    # experiment folder to attack; set by _update_wd() from the settings above
    WD = None

    @staticmethod
    def _update_wd():
        """Same folder name as run_model in the averaging script builds."""
        Config.WD = os.path.join(
            Config.PD, 'm2_nop_reconstruction_client_' + str(Config.CLIENTS)
            + "_vary_partition_size_fix_dataset_base_" + str(Config.MAXCLIENTS) + "_"
            + str(Config.CUTS[1]) + "_" + str(Config.data) + "_" + Config.DATA_DIST
            + ("_CliSerAvg" if Config.AVG_CLIENTS else "_SerAvg"))

    @staticmethod
    def load_config(dict_conf):
        """Override settings, e.g. from the command line. Values are converted to the type of the default."""
        for k, v in dict_conf.items():
            default = getattr(Config, k, None)
            if isinstance(v, str):
                if isinstance(default, bool):
                    v = v.lower() in ('1', 'true', 'yes')
                elif isinstance(default, int):
                    v = int(v)
                elif isinstance(default, float):
                    v = float(v)
            setattr(Config, k, v)
        if 'EPOCHS' in dict_conf and 'attack_epoch' not in dict_conf:
            Config.attack_epoch = str(Config.EPOCHS - 1)
        Config._update_wd()


Config._update_wd()