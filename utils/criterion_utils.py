from torch import nn

def get_criterion(config):
    return nn.CrossEntropyLoss()
