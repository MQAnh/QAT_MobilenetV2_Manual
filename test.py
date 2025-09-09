from torchvision import models
import torch
from models.mobilenet_v2_quantized import QuantizedMobilenetv2
from utils.utils import DotDict
from utils.load_model_dataloader import get_model_and_data_loader
from models.mobilenet_v2_quantized import QuantizedMobilenetv2
from utils.utils import (
    DotDict, 
    pass_data_through_range_estimators, 
    separate_parameters, 
    save_model,
)
from utils.optimizer_utils import get_optimzer_and_lr_scheduler
from train_processing.training import evaluate_model, train_model
from utils.criterion_utils import get_criterion
from ignite.metrics import Accuracy, Loss
from quantization.uniform_quantizers import AsymmetricUniformQuantizer
from quantization.range_estimators import CurrentMinMaxEstimator
from quantization.hijacker import QuantizationHijacker

config = DotDict({
    "act_quant" : True, 
    "weight_quant" : True,
    "n_bits" : 4,
    "max_numbatches" : 10,
    "learning_rate" : 1e-3,
    "momentum" : 0.9,
    "weight_decay" : 1e-4,
    "lr_scheduler" : "MultiStepLR:20:30:40",
    "num_epochs" : 50,
    "device" : "cuda",
    "save_checkpoint_dir" : "models/save_checkpoint", 
    "reestimate_bn_stats" : True,
    "wandb_name_project" : "mobilenet_v2_quantized",
    "wandb_name_experiment" : "full_precision_256_batchsize_training",
})

qprams = DotDict({
    "method": AsymmetricUniformQuantizer, 
    "n_bits": 4,
    "n_bits_act": 4, 
    "act_method": 4, 
    "per_channel_weights": False,
    "quant_setup": None, 
    "weight_range_method": CurrentMinMaxEstimator, 
    "act_range_method": CurrentMinMaxEstimator,
    "quantize_input":False, 
})

model = models.mobilenet_v2(pretrained=True)
model = QuantizedMobilenetv2(model)

model.set_quant_state(config.act_quant, config.weight_quant)
features = model.features
conv = features[0][0]
weight_conv = conv.weight
print("Weight conv before quantization: ", weight_conv[0][0][0])

model.eval()
device = next(model.parameters()).device
with torch.no_grad():
    inputs = torch.randn(64, 3, 32, 32).to(device)
    model(inputs)

conv = model.features[0][0]
weight_conv = conv.weight
print(features[0][0].weight_quantizer.quantizer.scale, 
      features[0][0].weight_quantizer.quantizer.zero_point)
print(features[0][0].weight_quantizer.quantizer(weight_conv[0][0][0]))
features[0][0].fix_ranges()
print("Weight conv after quantization: ", features[0][0].quantize_weights(weight_conv[0][0][0]))