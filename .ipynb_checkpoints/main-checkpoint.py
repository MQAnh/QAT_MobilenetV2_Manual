from utils.load_model_dataloader import get_model_and_data_loader
from models.mobilenet_v2_quantized import QuantizedMobilenetv2
from utils.utils import (
    DotDict, 
    pass_data_through_range_estimators, 
    separate_parameters, 
    save_model,
)
from utils.optimizer_utils import get_optimzer_and_lr_scheduler
from train_processing.training import evaluate_model, train_model
from utils.criterion_utils import get_criterion
from ignite.metrics import Accuracy, Loss

dir = 'models/pretrained_model.pth'
model, dataLoader = get_model_and_data_loader(dir)
trainLoader = dataLoader[0]
valLoader = dataLoader[1]

model = QuantizedMobilenetv2(model)

# with open("debug.log", "w", encoding="utf-8") as f:
#     print(model, file=f)

config = DotDict({
    "model" : model,
    "act_quant" : True, 
    "weight_quant" : True,
    "bit_width" : 4,
    "max_numbatches" : 10,
    "learning_rate" : 1e-1,
    "momentum" : 0.9,
    "weight_decay" : 1e-4,
    "lr_scheduler" : "MultiStepLR:30:40:50",
    "num_epochs" : 100,
    "device" : "cuda",
    "save_checkpoint_dir" : "models/save_checkpoint", 
    "reestimate_bn_stats" : True,
    "wandb_name_project" : "mobilenet_v2_quantized",
    "wandb_name_experiment" : "STE_4bit",
})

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

save_model(quant_model, 'models/quant_model_ste.pth')
