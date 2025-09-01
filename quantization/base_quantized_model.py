from typing import Union, Dict
from torch import Tensor
import torch
from torch import nn
from quantization.base_quantized_classes import (
    QuantizedModule,
    _set_layer_estimate_ranges,
    _set_layer_estimate_ranges_train,
    _set_layer_fix_ranges,
    _set_layer_learn_ranges
)
from quantization.base_quantizer import QuantizerBase

class QuantizedModel(nn.Module):
  """
  Class parent for quantized model (model)
  ----------

  Parameters :
    input_size : tuple of input dimension for the model
  """

  def __init__(self, input_size = (1, 3, 224, 224)):
    super().__init__()
    self.input_size = input_size

  def load_state_dict(
      self, state_dict : Dict[str, Tensor], strict : bool = True
  ):
    """
    Load flag and buffer first. Then run model with dummy input to init quantizer paramater and
    finally load full parameters.
    -----------------

    Parameters :
      state_dict : (dict) save all parameters
      strict : (bool) True : have to match all key in the state_dict
    """
    quant_state_dict = {
        k : v for k, v in state_dict.items() if k.endswith("_quant_a") or k.endswith("_quant_w")
    }

    if quant_state_dict :
      super().load_state_dict(quant_state_dict, strict = False)
    else :
      raise ValueError(
          "There are no quantization state of weights and activations in state_dict"
      )

    device = next(self.parameters()).device
    dummy_input = torch.rand(*self.input_size, device = device)

    with torch.no_grad():
      self.forward(dummy_input)

    super().load_state_dict(state_dict, strict)

  """Turn the Flag on"""
  def quantized_weights(self): #Loop for all parameter and turn on quantize mode them by create a torch.BoolTensor[True]
    def _fn(layer):
      if isinstance(layer, QuantizedModule):
        layer.quantized_weights()

    self.apply(_fn)

  def full_precision_weights(self): #Loop for all parameter and turn off quantize mode them by create a torch.BoolTensor[False]
    def _fn(layer):
      if isinstance(layer, QuantizedModule):
        layer.full_precision_weights()

    self.apply(_fn)

  def quantized_acts(self): #Loop for all parameter and turn on quantize mode them by create a torch.BoolTensor[True]
    def _fn(layer):
      if isinstance(layer, QuantizedModule):
        layer.quantized_acts()

    self.apply(_fn)

  def full_precision_acts(self): #Loop for all parameter and turn off quantize mode them by create a torch.BoolTensor[False]
    def _fn(layer):
      if isinstance(layer, QuantizedModule):
        layer.full_precision_acts()

    self.apply(_fn)

  def quantized(self): #turn on quantize mode all layers (weight + activation)
    def _fn(layer):
      if isinstance(layer, QuantizedModule):
        layer.quantized()

    self.apply(_fn)

  def full_precision(self): #turn off quantize mode all layers (weight + activation)
    def _fn(layer):
      if isinstance(layer, QuantizedModule):
        layer.full_precision()

    self.apply(_fn)

  def estimate_ranges(self):
    self.apply(_set_layer_estimate_ranges)

  def estimate_ranges_train(self):
    self.apply(_set_layer_estimate_ranges_train)

  def set_quant_state(self, weight_quant, act_quant):
    if act_quant:
      self.quantized_acts()
    else:
      self.full_precision_acts()

    if weight_quant:
      self.quantized_weights()
    else:
      self.full_precision_weights()

  def grad_scaling(self, grad_scaling=True):
    """
    turn on/off the grad_scaling mode
    """
    def _fn(module):
      if isinstance(module, QuantizerBase):
        module.grad_scaling = grad_scaling

    self.apply(_fn)

  def learn_ranges(self):
    self.apply(_set_layer_learn_ranges)

  def fix_ranges(self):
    self.apply(_set_layer_fix_ranges)

# Have to warp a model to run it

myModel = QuantizedModel()
sd = myModel.state_dict()

# print(sd.keys())