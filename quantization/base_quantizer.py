import torch.nn as nn

class QuantizerBase(nn.Module):
  """
  ParentClass for method Class such as AsymmetricUniformQuantizer, SymmetricUniformQuantizer.
  """
  def __init__(self, n_bits, per_channel = False, *args, **kwargs):
    super().__init__()
    self.n_bits = n_bits
    self.per_channel = per_channel
    self.state = None
    self.x_min_32 = self.x_max_32 = None

  @property
  def is_initialized(self):
    raise NotImplementedError()

  @property
  def x_min(self):
    raise NotImplementedError()

  @property
  def x_max(self):
    raise NotImplementedError()

  @property
  def symmetric(self):
    raise NotImplementedError()

  def forward(self, x_float):
    raise NotImplementedError()

  def _adjust_params_per_channel(self, x):
      raise NotImplementedError()

  def set_quant_range(self, x_min, x_max):
      raise NotImplementedError()

  def extra_repr(self):
      return "n_bits={}, per_channel={}, is_initalized={}".format(
          self.n_bits, self.per_channel, self.is_initialized
      )

  def reset(self):
      self._delta = None