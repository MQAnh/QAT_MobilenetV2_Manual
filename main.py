from utils.load_model_dataloader import get_model_and_data_loader
from models.mobilenet_v2_quantized import QuantizedMobilenetv2
from utils.utils import (
    DotDict, 
    pass_data_through_range_estimators, 
    separate_parameters, 
)
from utils.optimizer_utils import get_optimzer_and_lr_scheduler
from train_processing.training import train_model
from utils.criterion_utils import get_criterion
from ignite.metrics import Accuracy, Loss
from quantization.rounding_utils import round_ste_func, ewgs_func

# dir = 'models/pretrained_model.pth'
dir = None
model, dataLoader = get_model_and_data_loader(dir)
trainLoader = dataLoader[0]
valLoader = dataLoader[1]

config = DotDict({
    "model" : model,
    "act_quant" : True, 
    "weight_quant" : True,
    "weight_discretizer" : ewgs_func,
    "act_discretizer" : ewgs_func,
    "act_discretizer_args" : (0.01, ),
    "weight_discretizer_args" : (0.01, ),
    "bit_width" : 4,
    "max_numbatches" : 10,
    "learning_rate" : 1e-3,
    "momentum" : 0.9,
    "weight_decay" : 1e-4,
    "lr_scheduler" : "MultiStepLR:30:40:50:60",
    "num_epochs" : 70,
    "device" : "cuda",
    "save_checkpoint_dir" : "models/save_checkpoint", 
    "reestimate_bn_stats" : True,
    "wandb_name_project" : "mobilenet_v2_quantized",
    "wandb_name_experiment" : "ewgs_4bit_0.01scalingfactor",
})

qparams = DotDict({
    "n_bits" : config.bit_width, 
    "weight_discretizer" : config.weight_discretizer,
    "act_discretizer" : config.act_discretizer,
    "act_discretizer_args" : config.act_discretizer_args,
    "weight_discretizer_args" : config.weight_discretizer_args,
})


model = QuantizedMobilenetv2(model, **qparams)

with open("debug.log", "w", encoding="utf-8") as f:
    print(model, file=f)


pass_data_through_range_estimators(
    model = model, 
    dataLoader = trainLoader,
    act_quant = config.act_quant,
    weight_quant = config.weight_quant,
    max_numbatches = config.max_numbatches
)


quantizer_params, model_params, grad_params = separate_parameters(model)
optimzers, lr_scheduler = get_optimzer_and_lr_scheduler(
    model, 
    quantizer_params + model_params, 
    learning_rate = config.learning_rate,
    momentum = config.momentum,
    weight_decay = config.weight_decay,
    learning_rate_scheduler = config.lr_scheduler
)
criterion = get_criterion(config)
metrics = {"accuracy": Accuracy(), 
            "loss" : Loss(criterion)}

print(optimzers, lr_scheduler, criterion)

quant_model = train_model(
    model = model,
    trainLoader = trainLoader,
    valLoader = valLoader,
    device = config.device,
    learning_rate = config.learning_rate,
    num_epochs = config.num_epochs,
    criterion = criterion,
    optimizer = optimzers,
    metrics = metrics,
    lr_scheduler = lr_scheduler,
    save_checkpoint_dir = config.save_checkpoint_dir,
    config = config
)
