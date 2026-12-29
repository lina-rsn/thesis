#######################################################################################################################
# Federated Split Learning: vary partition size and fix dataset  (SerAvg: server parts averaged every epoch)
# Plain-PyTorch rewrite of model2_no_privacy_vary_partition_size_fix_dataset.py -- no PySyft.
#
# Averaging, as in the original:
#   - after each training epoch, the server part (piece 1) of every client pair is replaced by the plain,
#     unweighted mean over all CLIENTS copies (parameters only, no buffers).
#   - ADDED: if constant.AVG_CLIENTS (default True) the client parts (piece 0) are averaged the same way
#     (FedAvg on both sides, SplitFed-style). Set AVG_CLIENTS = False for the original server-only behaviour.
#   - afterwards the optimizers of every averaged piece are re-created (AdamW, fresh state), as the original did
#     when it re-sent the averaged models to the workers.
#   - original used param.set_(avg) and relied on .send() to give each worker its own copy; here
#     param.data.copy_(avg) is used, so the copies stay independent (set_ alone would tie them to one tensor).
#
# What PySyft did in the original, and what replaces it here:
#   sy.TorchHook / sy.VirtualWorker      -> removed. All "workers" lived in one process anyway.
#   tensor.send(w) / .get() / .move(w)   -> removed. Tensors stay on `device`.
#   loss.get()                           -> loss.item()
#   tensor.copy()   (syft method)        -> tensor.detach().clone()
#   nn.Sequential.copy() (syft method)   -> copy.deepcopy(...)   (in setup2_plain below)
#   sy.local_worker.clear_objects()      -> removed (nothing to clear).
#
# The split stays explicit: the server part is fed a *detached* copy of the client's activations,
# and the client part is updated from the gradient the server sends back (outputs[0].backward(grad)).
# This is the same gradient flow as the original, not one end-to-end backward.
#
# File layout (intermediate/Val, labels/Val, file names) is unchanged, so attack_script.py works as before.
#######################################################################################################################
import copy
import logging
import os
import time
from collections import defaultdict
from itertools import cycle
from pathlib import Path

import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn, optim
from torch.optim.lr_scheduler import ExponentialLR

#from FSL_algorithm.resources.functions import total_time_train
from classes import SplitNN
from ResNet18 import get_modelResNet18



# instead of helpers from ./resources
def split_sequential(model_all, cuts, thor):
    # cuts  nn.Sequential into THOR consecutive parts 
    parts = []
    for i in range(thor):
        end = None if i == thor - 1 else cuts[i + 1]
        parts.append(nn.Sequential(*list(model_all[cuts[i]:end])))
    return parts


def setup2_plain(model_all, device, constant): #instead of setup2
    
    local_models = {'model{}'.format(i): p.to(device)
                    for i, p in enumerate(split_sequential(model_all, constant.CUTS, constant.THOR))}
    models = {}
    for k in range(constant.CLIENTS):
        # every client gets its own independent copy of every part (as with .copy() in the original)
        models['models{}'.format(k + 1)] = [copy.deepcopy(p).to(device)
                                            for p in split_sequential(model_all, constant.CUTS, constant.THOR)]
    return local_models, models


def average_weights_plain(models, constant, thor):
    """Replace piece `thor` of every client pair by the unweighted mean over all CLIENTS (as average_weights)."""
    parts = [models['models{}'.format(k + 1)][thor] for k in range(constant.CLIENTS)]
    with torch.no_grad():
        for same_param in zip(*(p.parameters() for p in parts)):     # the u-th parameter of every copy
            avg = torch.stack([q.data for q in same_param]).mean(dim=0)
            for q in same_param:
                q.data.copy_(avg)                                    # independent copy per client pair


# ----------------------------------------------------------------------------------------------------------------------
def setup_logger(name, log_file):
    handler = logging.FileHandler(log_file)
    handler.setFormatter(logging.Formatter('%(name)s - %(levelname)s - %(message)s'))
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.addHandler(handler)
    return logger


def train(x, target, model):
    model.zero_grads()
    pred, forward_clients, forward_server, intermediate = model.forward(x)
    begin_server = time.time()
    loss = nn.CrossEntropyLoss()(pred, target)
    loss.backward()                                   # server part: grads down to inputs[1]
    backward_server = time.time() - begin_server
    backward_client = model.backward()                # client part: from the returned gradient
    step_times = model.step()
    return loss, pred, forward_clients, backward_client, forward_server, backward_server, step_times, intermediate


def log_metrics(logger, data, phase, cli, epoch, loss_value, targets_list, preds_list):
    if data in ('mnist', 'cifar10', 'VPN'):
        acc = torch.tensor(preds_list).eq(torch.tensor(targets_list)).float().mean()
        logger.debug('Phase: {} Cli:{} Epoch: {} Loss: {:.4f} F1_Score {:.4f}'.format(phase, cli, epoch, loss_value, acc))
    if data == 'covid':
        logger.debug('Phase: {} Cli:{} Epoch: {} Loss: {:.4f} F1_Score {:.4f}'.format(
            phase, cli, epoch, loss_value, f1_score(targets_list, preds_list)))


def run_model(device, dataloaders, data, constant, model_all=None):
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

    # ADDED: AVG_CLIENTS in config: True -> client AND server parts averaged (FSL to SFL V1),
    #                        False -> server parts only (as in the original script).
    avg_clients = getattr(constant, 'AVG_CLIENTS', True)
    wd = os.path.join(constant.PD, 'm2_nop_reconstruction_client_' + str(constant.CLIENTS)
                      + "_vary_partition_size_fix_dataset_base_" + str(constant.MAXCLIENTS) + "_"
                      + str(constant.CUTS[1]) + "_" + str(data) + "_" + constant.DATA_DIST
                      + ("_CliSerAvg" if avg_clients else "_SerAvg"))
    Path(wd).mkdir(parents=True, exist_ok=True)

    logs_dirpath = wd + '/logs/train/'
    Path(logs_dirpath).mkdir(parents=True, exist_ok=True)
    log_idx = 1
    while os.path.isfile(logs_dirpath + str(log_idx) + '.log'):
        log_idx += 1
    logger = setup_logger(str(log_idx), logs_dirpath + str(log_idx) + '.log')
    logger.debug("Is cuda available? " + str(torch.cuda.is_available()))

    path6 = wd + '/intermediate/Val/'
    path8 = wd + '/labels/Val/'
    for p in [wd + '/intermediate/Train/', wd + '/source/Train/', wd + '/labels/Train/',
              path6, wd + '/source/Val/', path8]:
        Path(p).mkdir(parents=True, exist_ok=True)

    # ---- model
    if model_all is None:
        if data == 'cifar10':
            model_all = get_modelResNet18(10, in_channels=3, pretrained=getattr(constant, 'PRETRAINED', False))
        else:
            raise ValueError('unknown dataset ' + str(data))

    local_models, models = setup2_plain(model_all, device, constant)

    # ---- optimizers (created once; the original re-created them at epoch 0 only because .send() replaced the params)
    optimizers, scheduler = {}, {}
    for k in range(constant.CLIENTS):
        key = 'optimizer{}'.format(k + 1)
        optimizers[key] = [
            optim.AdamW(m.parameters(), lr=constant.LR, betas=(0.9, 0.999), eps=1e-08, weight_decay=0.01, amsgrad=False)
            if constant.OPTIMIZER == 'Adam' else optim.SGD(m.parameters(), lr=0.03)
            for m in models['models{}'.format(k + 1)]]
        scheduler[key] = [ExponentialLR(o, gamma=0.9) for o in optimizers[key]]   

    splitNNs = {'splitNN{}'.format(k + 1): SplitNN(models['models{}'.format(k + 1)], optimizers['optimizer{}'.format(k + 1)])
                for k in range(constant.CLIENTS)}

    loader_cli_map = {i: [] for i in range(len(dataloaders['train']))}
    for cli_idx, loader_idx in zip(range(constant.CLIENTS), cycle(range(len(dataloaders['train'])))):
        loader_cli_map[loader_idx].append(cli_idx)

    for epoch in range(constant.EPOCHS):
        logger.debug('Epoch {}/{}'.format(epoch, constant.EPOCHS - 1))
        logger.debug('-' * 10)

        # =============================== training ===============================
        for s in splitNNs.values():
            s.train()
        running_loss = [0.0] * constant.CLIENTS
        lun = [0] * constant.CLIENTS
        target_tot, pred_tot = [], []
        cli_pred_map, cli_target_map = defaultdict(list), defaultdict(list)
        t = defaultdict(float)
        j = 0

        since = time.time()
        for dat_idx in range(len(dataloaders['train'])):
            for idx, (images, labels) in enumerate(dataloaders['train'][dat_idx]):
                cli = loader_cli_map[dat_idx][idx % len(loader_cli_map[dat_idx])]   # 0-based client index
                images, labels = images.to(device), labels.to(device)

                loss, output, c_f, c_b, s_f, s_b, step_times, intermediate = train(images, labels, splitNNs['splitNN{}'.format(cli + 1)])

                #CHANGED: client id instead of client number
                running_loss[cli] += loss.item()
                lun[cli] += len(images)

                target = labels.tolist()
                pred = output.detach().argmax(1).tolist()
                target_tot.append(target); pred_tot.append(pred)
                cli_target_map[cli + 1].append(target); cli_pred_map[cli + 1].append(pred)

                t['steptime_server'] += step_times[1]
                t['server'] += s_f + s_b; t['server_forw'] += s_f; t['server_back'] += s_b
                t['steptime_client'] += step_times[0]
                t['client'] += c_f + c_b; t['client_forw'] += c_f; t['client_back'] += c_b
                # (saving of training intermediates was commented out in the original; add torch.save here if needed)
                j += 1

        for cli in range(constant.CLIENTS):
            log_metrics(logger, data, 'train', cli, epoch, running_loss[cli] / max(lun[cli], 1),
                        sum(cli_target_map[cli + 1], []), sum(cli_pred_map[cli + 1], []))
        log_metrics(logger, data, 'train', 'all', epoch, sum(running_loss) / max(sum(lun), 1),
                    sum(target_tot, []), sum(pred_tot, []))

        # ---- average the client parts (piece 0) -- only if AVG_CLIENTS; the original had this call commented out
        averaging_time_client = 0
        if avg_clients:
            averaging_time_client = time.time()
            average_weights_plain(models, constant, 0)
            averaging_time_client = time.time() - averaging_time_client

        # ---- average the server parts (piece 1), as in the original
        averaging_time_server = time.time()
        average_weights_plain(models, constant, 1)
        averaging_time_server = time.time() - averaging_time_server

        #total_time_train(since, epoch, t['client'], t['client_forw'], t['client_back'], 0,
        #                 t['server'], t['server_forw'], t['server_back'], averaging_time_client, averaging_time_server,
        #                 t['steptime_client'], 0, t['steptime_server'], logger, "train:" + str(j))

        # ---- fresh optimizers for every averaged piece (original: re-send + new AdamW, always AdamW;
        # model3 (FL) does the same for averaged client parts). Assign into the existing lists: SplitNN holds them.
        averaged_pieces = range(0, constant.THOR) if avg_clients else range(1, constant.THOR)
        for k in range(constant.CLIENTS):
            key = 'optimizer{}'.format(k + 1)
            for i in averaged_pieces:
                opt = optim.AdamW(models['models{}'.format(k + 1)][i].parameters(), lr=constant.LR,
                                  betas=(0.9, 0.999), eps=1e-08, weight_decay=0.01, amsgrad=False)
                optimizers[key][i] = opt
                scheduler[key][i] = ExponentialLR(opt, gamma=0.9)

        # =============================== validation ===============================
        for s in splitNNs.values():
            s.eval()
        with torch.no_grad():
            for dat_idx in range(len(dataloaders['val'])):
                since = time.time()
                target_tot, pred_tot = [], []
                cli_pred_map, cli_target_map = defaultdict(list), defaultdict(list)
                running_loss_val, c_forw, s_forw = 0.0, 0.0, 0.0

                for idx, (images, labels) in enumerate(dataloaders['val'][dat_idx]):
                    cli = idx % constant.CLIENTS
                    images, labels = images.to(device), labels.to(device)
                    output, f_c, f_s, intermediate = splitNNs['splitNN{}'.format(cli + 1)].forwardVal(images)

                    if idx <= 100:   # same files/names as the original -> attack_script.py reads them unchanged
                        torch.save(images, wd + '/source/Val/' +  str(epoch) + '_Client_' + str(dat_idx) + "_" + str(idx) + '.pt')
                        torch.save(intermediate, path6 + str(epoch) + '_Client_' + str(dat_idx) + "_" + str(idx) + '.pt')
                        torch.save(labels,       path8 + str(epoch) + '_Client_' + str(dat_idx) + "_" + str(idx) + '.pt')

                    running_loss_val += nn.CrossEntropyLoss()(output, labels).item()
                    target = labels.tolist()
                    pred = output.argmax(1).tolist()
                    c_forw += f_c; s_forw += f_s
                    target_tot.append(target); pred_tot.append(pred)
                    cli_target_map[cli + 1].append(target); cli_pred_map[cli + 1].append(pred)

                #total_time_train(since, epoch, 0, c_forw, 0, 0, 0, s_forw, 0, 0, 0, 0, 0, 0, logger, "val" + str(dat_idx) + ":" + str(idx))

                for cli in range(constant.CLIENTS):
                    log_metrics(logger, data, 'val' + str(dat_idx), cli, epoch, running_loss[cli] / max(lun[cli], 1),
                                sum(cli_target_map[cli + 1], []), sum(cli_pred_map[cli + 1], []))
                tt, pt = sum(target_tot, []), sum(pred_tot, [])
                logger.debug(confusion_matrix(tt, pt))
                epoch_loss = running_loss_val / len(dataloaders['val'][dat_idx].dataset)
                if data in ('mnist', 'cifar10', 'VPN'):
                    acc = torch.tensor(pt).eq(torch.tensor(tt)).float().mean()
                    logger.debug('Phase: {}{} Epoch: {} Loss: {:.4f} Accuracy {:.4f}'.format('val', dat_idx, epoch, epoch_loss, acc))
                if data == 'covid':
                    logger.debug('Phase: {}{} Epoch: {} Loss: {:.4f} F1_Score {:.4f}'.format(
                        'val', dat_idx, epoch, epoch_loss, f1_score(tt, pt)))

                if torch.cuda.is_available():
                    logger.debug('{} {}'.format(torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()))