from .base_quantizer import QuantizerBase
from .rounding_utils import RoundStraightThrough, round_ste_func, scale_grad_func, ewgs_func
from utils.utils import QuantizerNotImplementedError

import torch

class AsymmetricUniformQuantizer(QuantizerBase):
  """
  Method for x_float discretization
  ----------

  Parameters :
    n_bits : (int) numBit discretization
    per_channel : (bool) per channel or per tensor
    scale_domain : (str) type of scale ("linear", "log")
  """

  def __init__(
      self,
      n_bits,
      scale_domain = "linear",
      per_channel = False,
      discretizer = round_ste_func,
      discretizer_arg = tuple(),
      grad_scaling = False,
      eps = 1e-8,
      *args,
      **kwargs,
    ) :
      super().__init__(n_bits, **kwargs)

      assert scale_domain in ["linear", "log"]
      self.register_buffer("_delta", None)
      self.register_buffer("_zero_float", None)
      self.discretizer = discretizer
      self.discretizer_arg = discretizer_arg
      self.scale_domain = scale_domain
      self.grad_scaling = grad_scaling
      self.eps = eps

  @property
  def delta(self):
    if self._delta is not None :
      return self._delta
    raise QuantizerNotImplementedError()

  @property
  def zero_float(self):
    if self._zero_float is not None :
      return self._zero_float
    raise QuantizerNotImplementedError()

  @property
  def is_initialized(self) :
    return self._delta is not None

  @property
  def symmetric(self) :
    return False

  @property
  def int_min(self) :
    return 0.0

  @property
  def int_max(self) :
    return (2 ** self.n_bits) - 1

  @property
  def scale(self) :
    if self.scale_domain == "linear" :
      return torch.clamp(self.delta, min = self.eps)
    else :
      return torch.exp(self.delta)

  @property
  def zero_point(self) :
    zero_point = self.discretizer(self.zero_float, *self.discretizer_arg)
    zero_point = torch.clamp(zero_point, min = self.int_min, max = self.int_max)
    return zero_point

  @property
  def x_max(self):
    return self.scale * (self.int_max - self.zero_point)

  @property
  def x_min(self):
    return self.scale * (self.int_min - self.zero_point)

  def to_integer_forward(self, x_float, *args, **kwargs):
    """
    Use for quantize a float tensor to int tensor
    -----------

    Parameters :
      x_float : full presion float tensor
    -----------

    Outputs :
      x_int : int quantized tensor
    """

    if self.grad_scaling:
      grad_scale = self.calculate_grad_scale(x_float)
      scale = scale_grad_func(self.scale, grad_scale)
      zero_point = (
          self.zero_point if self.symmetric else scale_grad_func(self.zero_point, grad_scale)
      )
    else:
      scale = self.scale
      zero_point = self.zero_point

    x_int = self.discretizer(x_float / scale, *self.discretizer_arg) + zero_point
    x_int = torch.clamp(x_int, self.int_min, self.int_max)

    return x_int

  def forward(self, x_float, *args, **kwargs):
    """
    Use for quantize x_float to x_quant
    -------------

    Parameters :
      x_float : full presion float tensor
    -----------

    Outputs :
      x_quant : float quantized - dequantized tensor
    """

    if self.per_channel :
      self._adjust_params_per_channel(x_float)

    if self.grad_scaling :
      grad_scale = self.calculate_grad_scale(x_float)
      scale = scale_grad_func(self.scale, grad_scale)
      zero_point = (
          self.zero_point if self.symmetric else scale_grad_func(self.zero_point, grad_scale)
      )
    else:
      scale = self.scale
      zero_point = self.zero_point

    x_int = self.to_integer_forward(x_float, *args, **kwargs)
    x_quant = scale * (x_int - zero_point)

    return x_quant

  def calculate_grad_scale(self, quant_tensor):
    """
    use for calculate gradient scale in LSQ paper
    -------------

    Parameters :
      quant_tensor : input tensor
    -------------

    Output :
      gradient scale factor
    """
    num_pos_levels = self.int_max  # Qp in LSQ paper
    num_elements = quant_tensor.numel()  # nfeatures or nweights in LSQ paper
    if self.per_channel:
      # In the per tensor case we do not sum the gradients over the output channel dimension
      num_elements /= quant_tensor.shape[0]

    return (num_pos_levels * num_elements) ** -0.5  # 1 / sqrt (Qn * nfeatures)

  def _adjust_params_per_channel(self, x):
    """
    when per_channel = True, it will adjust the shape of the _delta and _zero_float for fit with the layer
    -------------


    Paramater :
      x : input tensor
    """
    if x.dim != self.delta.dim :
      new_shape = [-1] + [1] * (len(x.shape) - 1)
      self._delta = self.delta.view(new_shape)
      if self._zero_float is not None :
        self._zero_float = self.zero_float.view(new_shape)

  def _tensorize_min_max(self, x_min, x_max):
    """
    convert x_min, x_max into tensor and ensure the valid of x_min and x_max
    -------------

    Parameters :
      x_min = float, 1D array, tensor
      x_max = float, 1D array, tensor

    -------------
    Output

      x_min = tensor float
      x_max = tensor float
    """

    if not torch.is_tensor(x_min):
      x_min = torch.tensor(x_min).float()
      x_max = torch.tensor(x_max).float()

    if x_min.dim() > 0 and len(x_min) > 1 and not self.per_channel:
      print(x_min)
      print(self.per_channel)
      raise ValueError(
          "x_min and x_max must be a float if per_tensor and a 1D tensor if per_channel"
      )

    #Ensure the valid of the tensor
    x_min = torch.min(x_min, torch.zeros_like(x_min))
    x_max = torch.max(x_max, torch.ones_like(x_max) * self.eps)

    return x_min, x_max

  def set_quant_range(self, x_min, x_max):
    """
    Set quantize parameter base on provied x_min and x_max

    -------------
    Parameter :
      x_min : (float or 1D tensor) min of the tensor or per_channel
      x_max : (float or 1D tensor) max of the tensor or per_channel
    """

    self.x_min_fp32, self.x_max_fp32 = x_min, x_max
    x_min, x_max = self._tensorize_min_max(x_min, x_max)
    self._delta = (x_max - x_min) / self.int_max
    self._zero_float = (-x_min / self.delta).detach()

    if self.scale_domain == "log":
      self._delta = torch.log(self.delta)

    self._delta = self._delta.detach()

  def make_range_trainable(self):
    # Converts trainable parameters to nn.Parameters
    if self.delta not in self.parameters():
        self._delta = torch.nn.Parameter(self._delta)
        self._zero_float = torch.nn.Parameter(self._zero_float)


  def fix_ranges(self):
    # Removes trainable quantization params from nn.Parameters
    if self.delta in self.parameters():
      _delta = self._delta.data
      _zero_float = self._zero_float.data
      del self._delta  # delete the parameter
      del self._zero_float
      self.register_buffer("_delta", _delta)
      self.register_buffer("_zero_float", _zero_float)


