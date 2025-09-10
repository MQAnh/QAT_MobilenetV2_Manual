import torch
import copy
from quantization.quantized_folded_bn import BNFusedHijacker

class ReestimateBNStats:
    def __init__(self, model, trainLoader, num_batches = 20):
        self.model = model
        self.data_loader = trainLoader
        self.num_batches = num_batches
    def __call__(self, engine): 
        # print("-- Reestimate current BN statistics --")
        reestimate_BN_stats(self.model, self.data_loader, self.num_batches)

def reestimate_BN_stats(model, data_loader, num_batches=20):
    model.eval()
    org_momentum = {}
    #save the org momentum and reset sum of running mean and var
    for name, module in model.named_modules():
        if isinstance(module, BNFusedHijacker):
            org_momentum[name] = module.momentum
            module.momentum = 1.0
            module.running_mean_sum = torch.zeros_like(module.running_mean)
            module.running_var_sum = torch.zeros_like(module.running_var)
            # Set all BNFusedHijacker modules to train mode for but not its children
            module.training = True
    
    # forward to calculate running mean, running var
    device = next(model.parameters()).device
    batch_count = 0
    with torch.no_grad():
        for x, y in data_loader:
            model(x.to(device))
            # We save the running mean/var to a buffer
            for name, module in model.named_modules():
                if isinstance(module, BNFusedHijacker):
                    module.running_mean_sum += module.running_mean
                    module.running_var_sum += module.running_var

            batch_count += 1
            if batch_count == num_batches:
                break
    
    # set new running mean/var and reset momentum
    for name, module in model.named_modules():
        if isinstance(module, BNFusedHijacker):
            module.running_mean = module.running_mean_sum / batch_count
            module.running_var = module.running_var_sum / batch_count
            # We reset the momentum in case it would be used anywhere else
            module.momentum = org_momentum[name]
    model.eval()
    


    
    