import torch
import torch.nn as nn
import numpy as np
from enum import Flag, auto
from utils.utils import to_numpy, MethodMap

# Lack MSE estimator
class RangeEstimatorBase(nn.Module):
  def __init__(self, per_channel = False, quantizer = None, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.register_buffer("current_xmax", None)
    self.register_buffer("current_xmin", None)
    self.per_channel = per_channel
    self.quantizer = quantizer
  def forward(self, x):
    """
    use for estimate range of x
    ------------

    Parameters :
      x : input tensor
    ------------

    Output :
      current_xmax : max of tensor x
      current_xmin : min of tensor x
    """
    raise NotImplementedError()

  def reset(self):
    self.current_xmax = None
    self.current_xmin = None

  def __repr__(self):
    lines = self.extra_repr().split("\n")
    extra_str = lines[0] if len(lines) == 1 else "\n  " + "\n  ".join(lines) + "\n"

    return self._get_name() + "(" + extra_str + ")"


class CurrentMinMaxEstimator(RangeEstimatorBase):
  def __init__(self, percentile = None, *args, **kwargs):
    self.percentile = percentile
    super().__init__(*args, **kwargs)

  def forward(self, x):
    if self.per_channel :
      x.view(x.shape[0], -1)
    if self.percentile :
      axis = -1 if self.per_channel else None
      data_np = to_numpy(x)
      x_min, x_max = np.percentile(
        data_np, (self.percentile, 100 - self.percentile), axis=axis
      )
      self.current_xmin = torch.tensor(x_min).to(x.device)
      self.current_xmax = torch.tensor(x_max).to(x.device)
    else :
      self.current_xmin = x.min(-1)[0].detach() if self.per_channel else x.min().detach()
      self.current_xmax = x.max(-1)[0].detach() if self.per_channel else x.max().detach()
    return self.current_xmin, self.current_xmax

class RunningMinMaxEstimator(RangeEstimatorBase):
  def __init__(self, momentum = 0.9, *args, **kwargs):
    self.momentum = momentum
    super().__init__(*args, **kwargs)

  def forward(self, x):
    if self.per_channel:
      x_flattened = x.view(x.shape[0], -1)
      x_min = x_flattened.min(-1)[0].detach()
      x_max = x_flattened.max(-1)[0].detach()
    else :
      x_min = torch.min(x).detach()
      x_max = torch.max(x).detach()

    if self.current_xmin is None :
      self.current_xmin = x_min
      self.current_xmax = x_max
    else :
      self.current_xmin = x_min * (1- self.momentum) + self.current_xmin * self.momentum
      self.current_xmax = x_max * (1- self.momentum) + self.current_xmax * self.momentum
    return self.current_xmin, self.current_xmax

class RangeEstimators(Flag):
  current_minmax = MethodMap(CurrentMinMaxEstimator)
  running_minmax = MethodMap(RunningMinMaxEstimator)

x = torch.tensor([[5, 10, 15, 20, 100],
                  [0, 0, 0, 0, 0],
                  [1, 2, 3, 4, 5]
                  ])

# engine = RunningMinMaxEstimator(per_channel = True)
# x_min, x_max = engine(x)
# print(x_min, x_max)