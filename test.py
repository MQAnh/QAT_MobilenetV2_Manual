from torchvision import models
import torch
from models.mobilenet_v2_quantized import QuantizedMobilenetv2
from utils.utils import DotDict

model = models.mobilenet_v2(pretrained=True)

print(model)

qprams = DotDict({
    "n_bits" : 8
})

quantized_model = QuantizedMobilenetv2(model, *qprams)

print(quantized_model)
