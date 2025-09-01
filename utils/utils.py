from xml.parsers.expat import model
import numpy as np
from enum import Flag, auto
from functools import partial
from collections import namedtuple
import torch
from quantization.base_quantizer import QuantizerBase
from quantization.rounding_utils import ParametrizedGradEstimatorBase

class DotDict(dict):
  """
  use as a dictionary but can attribute-style acess
  --------
  Example :
  DotDict mp = DotDict()
  mp = {
    'a' : 2,
    'b' : 3,
  }

  print(mp['a'])
  print(mp.b)
  """

  def __setattr__(self, key, value):
    self.__setitem__(key, value)
  def __delattr__(self, key):
    self.__delitem__(key)
  def __getattr__(self, key):
    if key in self:
      return self.__getitem__(key)
    raise AttributeError(f"Didn't found {key} in dotDict")

def to_numpy(tensor):
  if isinstance(tensor, np.ndarray):
    return tensor
  if hasattr(tensor, "is_cuda"):
    if tensor.is_cuda:
      return tensor.cpu().detach().numpy()
  if hasattr(tensor, "detach"):
      return tensor.detach().numpy()
  if hasattr(tensor, "numpy"):
      return tensor.numpy()

  return np.array(tensor)

class BaseEnumOptions(Flag):
    def __str__(self):
        return self.name

    @classmethod
    def list_names(cls):
        return [m.name for m in cls]

MethodMap = partial(namedtuple("MethodMap", ["value", "cls"]), auto())

class QuantizerNotImplementedError(Exception):
  """ Raise when quanitzer is not inited yet """
  def __init__(self):
    super(QuantizerNotImplementedError, self).__init__(
        "Quantizer is not inited yet"
    )

class QuantizerNotInitializedError(Exception):
    """Raised when a quantizer has not been initialized"""

    def __init__(self):
        super(QuantizerNotInitializedError, self).__init__(
            "Quantizer has  not been initialized yet"
        )

def pass_data_through_range_estimators(model, dataLoader, act_quant, weight_quant, max_numbatches):
  """
  Pass data through range estimators to init model quantize parameter
  --------------

  Parameters :
    - model : The model to be quantized
    - dataLoader : The data loader for the training data
    - act_quant : Whether to apply activation quantization
    - weight_quant : Whether to apply weight quantization
    - max_numbatches : The maximum number of batches to process
  ---------------
    
  Output : 
  - batch : the processed batch of data
  """

  print("Pass data for initialization processing") 
  device = next(model.parameters()).device
  batch = []
  model.eval()

  model.set_quant_state(act_quant, weight_quant)

  with torch.no_grad():
    for i, data in enumerate(dataLoader):
        if i >= max_numbatches:
          break
        print(f"Processing batch {i+1}/{max_numbatches}")
        inputs, labels = data
        inputs.to(device)
        batch.append((inputs, labels))
        model(inputs)

  return batch

def is_in_tensor(tensor, lst):
    return any([x is tensor for x in lst])

def separate_parameters(model):
  """
  Separate parameters into quantizer, model, and grad parameters to create optimizer
  ------------

  Parameters : 
    model : The model to be separated
  ------------

  Outputs : 
    quantizer_params : the quantizer parameters, ex : scale, zero_point
    model_params : the model parameters, ex : weights, bias of linear/conv
    grad_params : the gradient parameters, ex : Parameters found in the gradient estimators, ex : scale ewgs, ... (ParametrizedGradEstimatorBase)
  """

  print("\nSeparate parameters into quantizer, model, and grad parameters\n")

  quantizer_params = []
  model_params = []
  grad_params = []
  quantizer_params_name = []
  model_params_name = []
  grad_params_name = []

  with open("debug.log", "w", encoding="utf-8") as f:
      print(model, file=f)

  for name, module in model.named_parameters():
      print(f"processing module : {name}")
      if isinstance(module, QuantizerBase):
        for param_name, param in module.named_parameters(recurse=False):
            quantizer_params.append(param)
            quantizer_params_name.append(f"{name}.{param_name}")
      elif isinstance(module, ParametrizedGradEstimatorBase):
        for param_name, param in module.named_parameters(recurse=False):
            grad_params.append(param)
            grad_params_name.append(f"{name}.{param_name}")

  found_params = quantizer_params + grad_params
  model_params = [x for x in model.parameters() if not is_in_tensor(x, found_params)]
  model_params_name = [name for name, param in model.named_parameters() if is_in_tensor(param, model_params)]

  print(f"Quantizer parameters: {len(quantizer_params_name)}")
  print(quantizer_params_name)
  print(f"Model parameters: {len(model_params_name)}")
  print(model_params_name)
  print(f"Gradient parameters: {len(grad_params_name)}")
  print(grad_params_name)

  assert len(quantizer_params) + len(model_params) + len(grad_params) == len(list(model.parameters()))

  return quantizer_params, model_params, grad_params

def save_model(model, dir) :
   torch.save(model, dir)