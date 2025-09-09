import wandb
from ignite.contrib.handlers.wandb_logger import WandBLogger, OutputHandler, OptimizerParamsHandler
from ignite.engine import Events
import copy

def log_weights_oscillations(model): 
  conv = copy.deepcopy(model.features[0][0])
  conv.fix_ranges()
  
  # #debug
  # print(f"weight before quantize : {conv.weight[0][0][0]}")
  # print(f"weight after quantize : {conv.quantize_weights(conv.weight[0][0][0])}")
  
  return conv.quantize_weights(conv.weight[0][0][0][0])

def configure_wandb_logging(trainer, evaluator, model, name_project = "",  name_experiment = "", config = None):
    wandb.init(
        project=name_project,
        name=name_experiment,
        config=config
    )


    wandb_logger = WandBLogger()
    
    wandb_logger.attach(
        trainer,
        log_handler=OutputHandler(
            tag="train",
            metric_names=["loss", "accuracy"],
            global_step_transform=lambda e, _: e.state.epoch
        ),
        event_name=Events.EPOCH_COMPLETED,
    )

    @trainer.on(Events.EPOCH_COMPLETED)
    def log_weights(engine):
        weight = log_weights_oscillations(model)
        wandb.log(
            {
            "train/weight" : weight
            }, 
            step = engine.state.epoch
        )

    wandb_logger.attach(
        evaluator,
        log_handler=OutputHandler(
            tag="val",
            metric_names=["loss", "accuracy"],
            global_step_transform=lambda e, _: trainer.state.epoch
        ),
        event_name=Events.COMPLETED,
    )

    return wandb_logger
