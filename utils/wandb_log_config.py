import wandb
from ignite.contrib.handlers.wandb_logger import WandBLogger, OutputHandler
from ignite.engine import Events
import copy

def log_weights_oscillations(model): 
  linear = copy.deepcopy(model.classifier[1])
  linear.fix_ranges()
  if (not linear._quant_w): 
     return linear.weight[0]
  return linear.quantize_weights(linear.weight[0])

def configure_wandb_logging(trainer, evaluator, model, name_project = "",  name_experiment = "", config = None):
    wandb.init(
        project=name_project,
        name=name_experiment,
        config=config
    )


    wandb_logger = WandBLogger()
    
    # wandb_logger.attach(
    #     trainer,
    #     log_handler=OutputHandler(
    #         tag="train",
    #         metric_names=["loss", "accuracy"],
    #         global_step_transform=lambda e, _: e.state.epoch
    #     ),
    #     event_name=Events.EPOCH_COMPLETED,
    # )

    wandb.define_metric("weights/*", step_metric = "iteration")
    wandb.define_metric("train/loss", step_metric = "epoch")
    wandb.define_metric("train/accuracy", step_metric = "epoch")
    wandb.define_metric("val/loss", step_metric="epoch")
    wandb.define_metric("val/accuracy", step_metric="epoch")
    
    @trainer.on(Events.EPOCH_COMPLETED)
    def log_train(engine):
       cur_epoch = engine.state.epoch 
       loss = engine.state.metrics.get("loss", None)
       acc = engine.state.metrics.get("accuracy", None)
       wandb.log(
          {
            "epoch" : cur_epoch, 
            "train/loss" : loss,
            "train/accuracy" : acc
          },
       )

    @trainer.on(Events.EPOCH_COMPLETED)
    def log_val(engine):
       cur_epoch = engine.state.epoch 
       loss = evaluator.state.metrics.get("loss", None)
       acc = evaluator.state.metrics.get("accuracy", None)
       wandb.log(
          {
            "epoch" : cur_epoch, 
            "val/loss" : loss,
            "val/accuracy" : acc
          },
       )

    @trainer.on(Events.ITERATION_COMPLETED)
    def log_weights(engine):
        weight = log_weights_oscillations(model)
        for i in range(len(weight)):
            name_chart = f"weights/weight[{i}]"
            wandb.log(
                {
                "iteration": engine.state.iteration,
                name_chart : weight[i]
                }, 
            )

    # wandb_logger.attach(
    #     evaluator,
    #     log_handler=OutputHandler(
    #         tag="val",
    #         metric_names=["loss", "accuracy"],
    #         global_step_transform=lambda e, _: trainer.state.epoch
    #     ),
    #     event_name=Events.COMPLETED,
    # )

    return wandb_logger
