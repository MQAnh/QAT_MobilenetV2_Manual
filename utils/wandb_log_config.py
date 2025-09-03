import wandb
from ignite.contrib.handlers.wandb_logger import WandBLogger, OutputHandler, OptimizerParamsHandler
from ignite.engine import Events

def configure_wandb_logging(trainer, evaluator, name_project = "",  name_experiment = "", config = None):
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
