##################################################################################
#
# serves for the replication of the D3SFL paper
# orchestrates training & attack
# based on https://github.com/Shawn-CT/D3SFL/blob/master/main_cifar100.py
##################################################################################
# CHANGES:
# removed defence code
# added cifar 10 dataset
# added attack
# marked with #ADDED, #REMOVED, #MODIFIED
##################################################################################

import pickle
import numpy as np
import os
import torch
import torch
import numpy as np
import argparse
import random
import matplotlib.pyplot as plt
import torch.nn as nn
import time
import shutil
import util

from ServerPredictor import ServerPredictor


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_now_time():
    now = time.localtime()
    now_time = time.strftime("%Y-%m-%d-%H-%M-%S", now)  
    return now_time


def main(args):
    set_seed(args.seed)

    now_time = get_now_time()
    print(now_time)
    save = os.path.join(args.save, now_time + '_' + args.data + '_resnet18_cut' + str(args.cutting_layer) +
                        '_seed' + str(args.seed))

    # ADDED: number of classes follows the dataset 
    num_classes = {'cifar10': 10, 'cifar100': 100}[args.data]

    # REMOVED threshold, gan, gan_type, eta, Lambda, head_num_layer, num_head (defence settings);
    # ADDED cutting_layer, num_client, attack_model
    server = ServerPredictor(dataset=args.data, batch_size=args.batch_size,
                             lr=args.learning_rate, num_classes=num_classes, save_dir=save,
                             weight_decay=args.weight_decay, server_epoch=args.local_epochs,
                             client_sync_every_n_epoch=args.local_epochs, device=args.device,
                             cutting_layer=args.cutting_layer, num_client=args.num_client,
                             attack_model=args.attack_model)

    attack_at = set(args.attack_at) | {args.num_glob_iters}  # ADDED: always attack the final model
    for glob_iter in range(1, args.num_glob_iters+1):
        print("train round " + str(glob_iter))

        server.train_cifar(glob_iter)
        if args.attack and glob_iter in attack_at:  # ADDED: run the attack at the selected epochs
            server.MIA_attack(glob_iter, num_epochs=args.attack_epochs, num_victim=args.num_victim,
                              target_client=args.target_client)
    log = "Best Average Validation Accuracy is {:.4f}"
    print(log.format(server.best_avg_accu))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',type=str,default='mps',help='')
    # MODIFIED: added choices; cifar10 is default
    parser.add_argument('--data', type=str, default='cifar10', choices=['cifar10', 'cifar100'], help='dataset')
    # REMOVED: --num_classes (derived from --data)
    parser.add_argument('--batch_size',type=int,default=128,help='batch size')
    parser.add_argument('--learning_rate',type=float,default=0.05,help='learning rate')
    parser.add_argument('--weight_decay',type=float,default=5e-4,help='weight decay rate')
    parser.add_argument('--num_glob_iters',type=int,default=200,help='')
    parser.add_argument('--local_epochs',type=int,default=1,help='')
    # REMOVED: --threshold (SFDS mask threshold delta)
    parser.add_argument('--seed',type=int,default=125,help='random seed')
    parser.add_argument('--save',type=str,default='log',help='save path')
    # REMOVED: --gan (adversarial training of a local inversion model)
    # REMOVED: --gan_type (architecture of that local inversion model; see --attack_model)
    # REMOVED: --eta (weight of the SFDS sparsity loss)
    # REMOVED: --Lambda (weight of the VDDD diversity loss)
    # REMOVED: --head_num_layer (number of VDDD sub-network layers)
    # REMOVED: --num_head (number of VDDD sub-heads per layer)
    # ADDED: model split and federation
    parser.add_argument('--cutting_layer', type=int, default=1, choices=[1, 2, 3, 4],
                        help='ResNet-18 stages on the client: 1=stem (64x32x32), 2=+layer1 (64x32x32), '
                             '3=+layer2 (128x16x16), 4=+layer3 (256x8x8)')
    parser.add_argument('--num_client', type=int, default=5, help='number of clients') #CHANGED TO 5
    # ADDED attack settings
    parser.add_argument('--no_attack', dest='attack', action='store_false', help='only train, no attack')
    parser.add_argument('--attack_at', type=int, nargs='*', default=[1, 10, 50, 100, 200],
                        help='epochs after which the attack is run (the last epoch is always included)')
    parser.add_argument('--attack_model', type=str, default='res_normN4C64',
                        help="attacker's inversion model: res_normN<N>C<C>, conv_normN<N>C<C> or custom")
    parser.add_argument('--attack_epochs', type=int, default=50, help="training epochs of the attacker's model")
    parser.add_argument('--num_victim', type=int, default=1000, help='number of victim training images')
    parser.add_argument('--target_client', type=int, default=0, help='client whose data is reconstructed')


    args = parser.parse_args()
    print(args.seed)
    main(args)
