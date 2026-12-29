##################################################################################
#
# serves for the replication of the FSL paper
# implements the class for the split model
# based on https://github.com/HEECMA-BU/FSL/blob/main/FSL_algorithm/resources/classes.py
# 
##################################################################################
#
# CHANGES FROM THE ORIGINAL SCRIPT:
# rewritten to use torch insted of pysyft
# set number of clients to 5
# added the resnet 18 model
# bottelneck removed ?
# removing bottelneck, atacker aware training and defences code
##################################################################################



import torch
from torch import nn, optim
import time


class SplitNN:
    """Plain-PyTorch MultiSplitNN: models[0] = client part, models[1:] = server part(s)."""

    def __init__(self, models, optimizers):
        self.models = models
        self.optimizers = optimizers
        self.inputs = [None] * len(models)
        self.outputs = [None] * len(models)

    def _forward(self, x):
        t0 = time.time()
        self.inputs[0] = x
        self.outputs[0] = self.models[0](x)
        forward_clients = time.time() - t0
        intermediate = self.outputs[0].detach().clone()          # smashed data the server receives

        t0 = time.time()
        for i in range(1, len(self.models)):
            # cut the graph: the server only sees the activations, not the client's graph
            self.inputs[i] = self.outputs[i - 1].detach().requires_grad_()
            self.outputs[i] = self.models[i](self.inputs[i])
        forward_server = time.time() - t0
        return self.outputs[-1], forward_clients, forward_server, intermediate

    forward = _forward
    forwardVal = _forward

    def backward(self):
        """Send the gradient w.r.t. each part's input back to the previous part."""
        t0 = time.time()
        for i in range(len(self.models) - 2, -1, -1):
            self.outputs[i].backward(self.inputs[i + 1].grad)
        return time.time() - t0

    def zero_grads(self):
        for opt in self.optimizers:
            opt.zero_grad()

    def step(self):
        step_time = []
        for opt in self.optimizers:
            t0 = time.time()
            opt.step()
            step_time.append(time.time() - t0)
        return step_time

    def train(self):
        for m in self.models:
            m.train()

    def eval(self):
        for m in self.models:
            m.eval()
