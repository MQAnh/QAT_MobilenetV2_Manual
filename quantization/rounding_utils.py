from torch.autograd import Function
import torch
from torch import nn

class RoundStraightThrough(Function):
  @staticmethod
  def forward(ctx, x) :
    return torch.round(x)

  @staticmethod
  def backward(ctx, x) :
    return x

class ScaleGradient(Function):
    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = scale
        return x

    @staticmethod
    def backward(ctx, output_grad):
        return output_grad * ctx.scale, None
    
class ParametrizedGradEstimatorBase(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self._trainable = False

    def make_grad_params_trainable(self):
        self._trainable = True
        for name, buf in self.named_buffers(recurse=False):
            setattr(self, name, torch.nn.Parameter(buf))

    def make_grad_params_tensor(self):
        self._trainable = False
        for name, param in self.named_parameters(recurse=False):
            cur_value = param.data
            delattr(self, name)
            self.register_buffer(name, cur_value)

    def forward(self, x):
        raise NotImplementedError()

class EWGSFunctional(Function):
    """
    Use for adjust x_in, try to attach x_in into the nearest bin center
    """
    @staticmethod
    def forward(ctx, x_in, scaling_factor):
        x_int = torch.round(x_in)
        ctx._scaling_factor = scaling_factor
        ctx.save_for_backward(x_in - x_int)
        return x_int

    @staticmethod
    def backward(ctx, g):
        diff = ctx.saved_tensors[0]
        delta = ctx._scaling_factor
        scale = 1 + delta * torch.sign(g) * diff
        return g * scale, None, None


class EWGSDiscretizer(ParametrizedGradEstimatorBase):
    def __init__(self, scaling_factor=0.2):
        super().__init__()
        self.register_buffer("scaling_factor", torch.tensor(scaling_factor))

    def forward(self, x):
        return ewgs_func(x, self.scaling_factor)

    def extra_repr(self):
        return f"scaling_factor={self.scaling_factor.item()}"

     
      

round_ste_func = RoundStraightThrough.apply
scale_grad_func = ScaleGradient.apply
ewgs_func = EWGSFunctional.apply