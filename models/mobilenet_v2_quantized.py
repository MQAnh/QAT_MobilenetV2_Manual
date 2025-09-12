from torchvision.models.mobilenetv2 import InvertedResidual
from quantization.base_quantized_classes import QuantizedActivation, FP32Acts
from quantization.base_quantized_model import QuantizedModel
from quantization.autoquant_utils import quantize_model, quantize_sequential, Flattener, BNQConv

class QuantizedInvertedResidual(QuantizedActivation):
  """
  Use for quantizing an InvertedResidual block
  ----------------------------------------------
  Parametes :
      inv_res_orig : The original InvertedResidual block
  Output :
      A quantized InvertedResidual block
  """
  def __init__(self, inv_res_orig, **quant_params):
    super().__init__(**quant_params)
    self.use_res_connect = inv_res_orig.use_res_connect
    self.conv = quantize_sequential(inv_res_orig.conv, **quant_params)

  def forward(self, x):
    if self.use_res_connect :
      x = x + self.conv(x)
      return self.quantize_activations(x)
    else :
      return self.conv(x)


class QuantizedMobilenetv2(QuantizedModel):
  def __init__(self, model_fp, input_size=(1, 3, 224, 224), quant_setup = None, **quant_params):
    super().__init__(input_size)
    specials = {InvertedResidual : QuantizedInvertedResidual}
    quantize_input = quant_setup and quant_setup == "LSQ_paper"
    self.features = quantize_sequential(
        model_fp.features,
        tie_activation_quantizers=not quantize_input,
        specials=specials,
        **quant_params,
    )

    self.flattener = Flattener()
    self.classifier = quantize_model(model_fp.classifier, **quant_params)

    if quant_setup == "FP_logits":
        print("Do not quantize output of FC layer")
        self.classifier[1].activation_quantizer = FP32Acts()
        # self.classifier.activation_quantizer = FP32Acts()  # no activation quantization of logits
    elif quant_setup == "fc4":
        self.features[0][0].weight_quantizer.quantizer.n_bits = 8 # first layer use 8 bits
        self.classifier[1].weight_quantizer.quantizer.n_bits = 4 # fc using 4 bits
    elif quant_setup == "fc4_dw8":
        print("\n\n### fc4_dw8 setup ###\n\n")
        # FC layer in 4 bits, depth-wise separable once in 8 bit
        self.features[0][0].weight_quantizer.quantizer.n_bits = 8
        self.classifier[1].weight_quantizer.quantizer.n_bits = 4
        for name, module in self.named_modules():
            if isinstance(module, BNQConv) and module.groups == module.in_channels:
                module.weight_quantizer.quantizer.n_bits = 8
                print(f"Set layer {name} to 8 bits")
    elif quant_setup == "LSQ":
        print("Set quantization to LSQ (first+last layer in 8 bits)")
        # Weights of the first layer
        self.features[0][0].weight_quantizer.quantizer.n_bits = 8
        # The quantizer of the last conv_layer layer (input to avgpool with tied quantizers)
        self.features[-2][0].activation_quantizer.quantizer.n_bits = 8
        # Weights of the last layer
        self.classifier[1].weight_quantizer.quantizer.n_bits = 8
        # no activation quantization of logits
        self.classifier[1].activation_quantizer = FP32Acts()
    elif quant_setup == "LSQ_paper":
        # Weights of the first layer
        self.features[0][0].activation_quantizer = FP32Acts()
        self.features[0][0].weight_quantizer.quantizer.n_bits = 8
        # Weights of the last layer
        self.classifier[1].weight_quantizer.quantizer.n_bits = 8
        self.classifier[1].activation_quantizer.quantizer.n_bits = 8
        # Set all QuantizedActivations to FP32
        for layer in self.features.modules():
            if isinstance(layer, QuantizedActivation):
                layer.activation_quantizer = FP32Acts()
    elif quant_setup is not None and quant_setup != "all":
        raise ValueError(
            "Quantization setup '{}' not supported for MobilenetV2".format(quant_setup)
        )

  def forward(self, x):
    x = self.features(x)
    x = self.flattener(x)
    x = self.classifier(x)
    return x