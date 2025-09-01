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
   pass

round_ste_func = RoundStraightThrough.apply
scale_grad_func = ScaleGradient.apply