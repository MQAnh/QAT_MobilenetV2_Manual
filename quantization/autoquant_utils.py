from torch.nn import functional as F
import torch.nn as nn
from quantization.hijacker import QuantizationHijacker
from quantization.quantized_folded_bn import BNFusedHijacker
from quantization.quantization_manager import QuantizationManager
from quantization.base_quantized_classes import QuantizedActivation
from quantization.hijacker import activations_set
from quantization.base_quantized_classes import QuantizedModule

class QuantConv1d(QuantizationHijacker, nn.Conv1d):
  """
  run_forward is called when forward is called and is defined in QuantizationHijacker.
  it just forwards the input through the convolutional layer and this class is wrap by QuantizationHijacker
  """
  def run_forward(self, x, weight, bias, offsets=None):
    return F.conv1d(
      x.contiguous(),
      weight.contiguous(),
      bias=bias,
      stride=self.stride,
      padding=self.padding,
      dilation=self.dilation,
      groups=self.groups,
    )

class QuantConv(QuantizationHijacker, nn.Conv2d):
  def run_forward(self, x, weight, bias, offsets=None):
    return F.conv2d(
      x.contiguous(),
      weight.contiguous(),
      bias=bias,
      stride=self.stride,
      padding=self.padding,
      dilation=self.dilation,
      groups=self.groups,
    )

class QuantLinear(QuantizationHijacker, nn.Linear):
  def run_forward(self, x, weight, bias, offsets=None):
    return F.linear(x.contiguous(), weight.contiguous(), bias=bias)

class BNQConv1d(BNFusedHijacker, nn.Conv1d):
  def run_forward(self, x, weight, bias, offsets=None):
      return F.conv1d(
          x.contiguous(),
          weight.contiguous(),
          bias=bias,
          stride=self.stride,
          padding=self.padding,
          dilation=self.dilation,
          groups=self.groups,
      )


class BNQConv(BNFusedHijacker, nn.Conv2d):
  def run_forward(self, x, weight, bias, offsets=None):
      return F.conv2d(
          x.contiguous(),
          weight.contiguous(),
          bias=bias,
          stride=self.stride,
          padding=self.padding,
          dilation=self.dilation,
          groups=self.groups,
      )


class BNQLinear(BNFusedHijacker, nn.Linear):
  def run_forward(self, x, weight, bias, offsets=None):
      return F.linear(x.contiguous(), weight.contiguous(), bias=bias)

class QuantizedActivationWrapper(QuantizedActivation):
  """
  It allow Quantize Activation fuction using tie_activation_function.
  During training, some special layer such as Avarge, min, max pooling dosn't change
  too much range. Create new quantizer (re-estiamate range) can make the more change.
  ----------
  Parameters :
    layer : current later
    tie_activation_quantizer : (bool) tie the input and output quantizer
    input_quantizer : (QuantizationManager)
  """

  def __init__(
      self,
      layer,
      tie_activation_quantizers = False,
      input_quantizer : QuantizationManager = None,
      *args,
      **kwargs,
  ):
    super().__init__(*args, **kwargs)
    self.tie_activation_quantizers = tie_activation_quantizers
    if input_quantizer:
      assert isinstance(input_quantizer, QuantizationManager)
      self.activation_quantizer = input_quantizer
    self.layer = layer

  def quantize_activations_no_range_update(self, x):
    if self._quant_a:
        return self.activation_quantizer.quantizer(x)
    else:
        return x

  def forward(self, x):
    x = self.layer(x)
    if self.tie_activation_quantizers:
        # The input activation quantizer is used to quantize the activation
        # but without updating the quantization range
        return self.quantize_activations_no_range_update(x)
    else:
        return self.quantize_activations(x)

  def extra_repr(self):
      return f"tie_activation_quantizers={self.tie_activation_quantizers}"

from torch.nn.modules.conv import _ConvNd
from torch.nn.modules.pooling import _AdaptiveAvgPoolNd, _AvgPoolNd


def get_conv_args(module):
  args = dict(
      in_channels=module.in_channels,
      out_channels=module.out_channels,
      kernel_size=module.kernel_size,
      stride=module.stride,
      padding=module.padding,
      dilation=module.dilation,
      groups=module.groups,
      bias=module.bias is not None,
  )
  if isinstance(module, (nn.ConvTranspose1d, nn.ConvTranspose2d)):
      args["output_padding"] = module.output_padding
  return args

def get_linear_args(module):
  args = dict(
      in_features=module.in_features,
      out_features=module.out_features,
      bias=module.bias is not None,
  )
  return args


def get_layernorm_args(module):
  args = dict(normalized_shape=module.normalized_shape, eps=module.eps)
  return args


def get_module_args(mod, act):
  if isinstance(mod, _ConvNd):
      kwargs = get_conv_args(mod)
  elif isinstance(mod, nn.Linear):
      kwargs = get_linear_args(mod)
  elif isinstance(mod, nn.LayerNorm):
      kwargs = get_layernorm_args(mod)
  else:
      raise ValueError

  kwargs["activation"] = act

  return kwargs

def get_act(module, i):
  """
  return the activation fuction after this index (if available)
  """
  # Case 1 : conv/linear + activation
  if i + 1 < len(module) and isinstance(module[i+1], tuple(activations_set)):
    return module[i+1], i+1
  # Case 2 : conv/linear + BN + activation
  if i + 2 < len(module) and next_bn(module, i) and isinstance(module[i+2], tuple(activations_set)):
    return module[i+2], i+2
  # Case 3 : conv + BN + X -> return False
  # Case 5 : conv + X -> return False
  return None, None

def next_bn(module, i):
  """
  return true when the next index is BN layer
  """
  return i + 1 < len(module) and isinstance(module[i+1], (nn.BatchNorm2d, nn.BatchNorm1d))

non_bn_module_map = {
  nn.Conv1d: QuantConv1d,
  nn.Conv2d: QuantConv,
  nn.Linear: QuantLinear,
}
bn_module_map = {
    nn.Conv1d: BNQConv1d,
    nn.Conv2d: BNQConv,
    nn.Linear: BNQLinear
}
non_param_modules = (_AdaptiveAvgPoolNd, _AvgPoolNd)

def fold_bn(module, i, **quant_params):
  """
  process quantized conv, linear, transpose conv layer
  fuse BN (if get BN)
  """

  bn = next_bn(module, i)
  act, act_idx = get_act(module, i)
  modmap = bn_module_map if bn else non_bn_module_map
  modtype = modmap[type(module[i])]

  kwargs = get_module_args(module[i], act)
  new_module = modtype(**kwargs, **quant_params)
  new_module.weight.data = module[i].weight.data.clone()

  if bn:
      new_module.gamma.data = module[i + 1].weight.data.clone()
      new_module.beta.data = module[i + 1].bias.data.clone()
      new_module.running_mean.data = module[i + 1].running_mean.data.clone()
      new_module.running_var.data = module[i + 1].running_var.data.clone()
      if module[i].bias is not None:
          new_module.running_mean.data -= module[i].bias.data
          print("Warning: bias in conv/linear before batch normalization.")
      new_module.epsilon = module[i + 1].eps

  elif module[i].bias is not None:
      new_module.bias.data = module[i].bias.data.clone()

  # #debug
  # import torch
  # print(f"weight before qat : {new_module.weight.data[0][0][0]}")
  # new_module.quantized_weights()
  # print(new_module._quant_w)
  # inputs = torch.randn(64, 3, 32, 32)
  # print(type(new_module))
  # new_module(inputs)
  # print(f"weight after qat : {new_module.weight.data[0][0][0]}")
  # exit(0)

  return new_module, i + int(bool(act)) + int(bn) + 1

import copy
import warnings

def quantize_sequential(model, specials = None, tie_activation_quantizers = False, **quant_params):
  """
  Try to quantize on module in sequential container
  ---------

  Parameters :
    model : (submodel nn.Sequential) model have to quantize
    specials : (dict) A dictionary to map a original layer to quantize layer
    tie_actiavation_quantizers : (bool) a flag to make tie input and output of some layer use same activation quantizer
  ---------

  Returns :
    quant_modules : a sequential with all quantized module
  """

  specials = specials or dict()
  i = 0
  quant_modules = []
  while i < len(model):
    # print(i, model[i])
    if isinstance(model[i], QuantizedModule): #skip if QuantizedModule
      quant_modules.append(model[i])
    elif type(model[i]) in non_bn_module_map : #fuse specials layer
      new_module, new_i = fold_bn(model, i, **quant_params)
      quant_modules.append(new_module)
      i = new_i
      continue
    elif type(model[i]) in specials: #process specials layer
      quant_modules.append(specials[type(model[i])](model[i], **quant_params)) # Ex : QuantizedInvertedResidual(model[i], **quant_params)
    elif isinstance(model[i], non_param_modules): # Process layer without learnable parameters such as relu, dropout, ...
      input_quantizer = None
      if quant_modules and isinstance(quant_modules[-1], QuantizedModule):
        last_layer = quant_modules[-1]
        input_quantizer = last_layer.activation_quantizer
      elif (
          quant_modules
          and isinstance(quant_modules[-1], nn.Sequential)
          and isinstance(quant_modules[-1][-1], QuantizedModule)
      ) :
        last_layer = quant_modules[-1][-1] # The last layer on quant_modules
        input_quantizer = quant_modules[-1][-1].activation_quantizer # The quantizer of the last layer, the input quantizer of this layer
      if input_quantizer and tie_activation_quantizers:
        """
        nn.Sequential(
          QuantizedConv2d(...),                      # Conv lượng tử
          QuantizedActivationWrapper(ReLU, ...),     # ReLU được bọc lượng tử hóa
          QuantizedActivationWrapper(AvgPool2d, ...),# Pooling được bọc lượng tử hóa
        )
        """
        print(
          f"Tying input quantizer {i-1}^th layer of type {type(last_layer)} to the "
          f"quantized {type(model[i])} following it"
        )
        quant_modules.append(
          QuantizedActivationWrapper(
            model[i],
            tie_activation_quantizers=tie_activation_quantizers,
            input_quantizer=input_quantizer,
            **quant_params,
          )
        )
      else :
        # Input quantizer not found
        quant_modules.append(QuantizedActivationWrapper(model[i], **quant_params))
        if tie_activation_quantizers:
          warnings.warn("Input quantizer not found, so we do not tie quantizers")
    else:
        quant_modules.append(quantize_model(model[i], specials=specials, **quant_params))
    i += 1
  return nn.Sequential(*quant_modules)

def quantize_model(model, specials = None, tie_activation_quantizers=False, **quant_params):
  specials = specials or dict()

  if isinstance(model, nn.Sequential):
      quant_model = quantize_sequential(
          model, specials, tie_activation_quantizers, **quant_params
      )

  elif type(model) in specials:
      quant_model = specials[type(model)](model, **quant_params)

  elif isinstance(model, non_param_modules):
      quant_model = QuantizedActivationWrapper(model, **quant_params)

  elif type(model) in non_bn_module_map:
      # If we do isinstance() then we might run into issues with modules that inherit from
      # one of these classes, for whatever reason
      modtype = non_bn_module_map[type(model)]
      kwargs = get_module_args(model, None)
      quant_model = modtype(**kwargs, **quant_params)

      quant_model.weight.data = model.weight.data
      if getattr(model, "bias", None) is not None:
          quant_model.bias.data = model.bias.data

  else:
      # Unknown type, try to quantize all child modules
      quant_model = copy.deepcopy(model)
      for name, module in quant_model._modules.items():
          new_model = quantize_model(module, specials=specials, **quant_params)
          if new_model is not None:
              setattr(quant_model, name, new_model)

  return quant_model

class Flattener(nn.Module):
    def forward(self, x):
        return x.view(x.shape[0], -1)






