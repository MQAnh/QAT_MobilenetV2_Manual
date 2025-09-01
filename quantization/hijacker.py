from torch import nn
from quantization.base_quantizer import QuantizerBase
from quantization.range_estimators import RangeEstimatorBase, CurrentMinMaxEstimator, RunningMinMaxEstimator, RangeEstimators
from quantization.base_quantized_classes import QuantizedModule
from quantization.quantization_manager import QuantizationManager

activations_set = [
    nn.ReLU,
    nn.ReLU6,
    nn.Hardtanh,
    nn.Sigmoid,
    nn.Tanh,
    nn.GELU,
    nn.PReLU,
    # Swish,
    # # SwishMe,
    # HardSwish,
    # # HardSwishMe,
    # HardSigmoid,
    # # HardSigmoidMe,
]

import copy

class QuantizationHijacker(QuantizedModule):
  """
  Mixin class that will "hijacks" the forward pass in module to perform quantization
  and make dequantization in the output
  -----------
  Example :
    class HijackedLinear(QuantizationHijacker, nn.Linear)
      def run_forward(*args, **kwargs):
        pass
  """
  def __init__(self, *args, activation: nn.Module = None, **kwargs):
    super().__init__(*args, **kwargs)
    if activation :
      assert isinstance(activation, tuple(activations_set)), str(activation)

    self.activation_function = copy.deepcopy(activation) if activation else None

    self.activation_quantizer = QuantizationManager(
      qmethod=self.act_method,
      init=self.act_range_method,
      qparams=self.act_qparams,
      range_estim_params=self.act_range_options,
    )
    if self.weight_range_method == RangeEstimators.current_minmax:
      weight_init_params = dict(percentile=self.percentile)
    else:
      weight_init_params = self.weight_range_options

    self.weight_quantizer = QuantizationManager( #create weight quantizer
      qmethod=self.method,
      init=self.weight_range_method,
      per_channel=self.per_channel_weights,
      qparams=self.weight_qparams,
      range_estim_params=weight_init_params,
    )
  def forward(self, x, offsets = None):
    """
    use to create a quantized layer durring forward pass
    Flow :
            quantize input (option)
            quantize weights
            run forward pass
            apply activation
            quantize output (option)
    """

    #quantize inputs
    if self.quantize_input and self._quant_a :
      x = self.activation_quantizer(x)

    #quantize weights
    weights, bias = self.get_params()

    #run forward_pass
    res = self.run_forward(x, weights, bias, offsets = offsets)

    #Apply activation fuction (apply for fuse layer)
    if self.activation_function is not None :
      res = self.activation_function(res)

    #quantize output
    if not self.quantize_input and self._quant_a :
      res = self.activation_quantizer(res)
    return res

  def get_params(self):
    weights, bias = self.get_weight_bias()

    if self._quant_w :
      weights = self.quantize_weights(weights)

    return weights, bias

  def quantize_weights(self, weights):
    return self.weight_quantizer(weights)

  def get_weight_bias(self):
    bias = None
    if hasattr(self, "bias"):
      bias = self.bias
    return self.weight, bias
  def run_forward(self, x, weight, bias, offsets = None):
    raise NotImplementedError()

  def extra_repr(self):
    activation = "input" if self.quantize_input else "output"
    return f"{super().extra_repr()}-{activation}"


    if self._quant_w :
      weights = self.quantize_weights(weights)

    return weights, bias

  def quantize_weights(self, weights):
    return self.weight_quantizer(weights)

  def get_weight_bias(self):
    bias = None
    if hasattr(self, "bias"):
      bias = self.bias
    return self.weight, bias
  def run_forward(self, x, weight, bias, offsets = None):
    raise NotImplementedError()

  def extra_repr(self):
    activation = "input" if self.quantize_input else "output"
    return f"{super().extra_repr()}-{activation}"

