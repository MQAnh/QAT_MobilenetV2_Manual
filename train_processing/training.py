import torch
from torch import nn, optim
from ignite.engine import Events, create_supervised_trainer, create_supervised_evaluator
from ignite.handlers import Checkpoint, global_step_from_engine
from utils.qat_utils import ReestimateBNStats
import wandb
from ignite.contrib.handlers.wandb_logger import WandBLogger, OutputHandler, OptimizerParamsHandler


def custom_output_transform(x, y, y_pred, loss) :
   return y_pred, y

def log_training_results(trainer, optimizer): 
   learning_rate = optimizer.param_groups[0]["lr"]
   log_metrics(trainer.state.metrics, "Training", trainer.state.epoch, learning_rate)

def log_metrics(metrics, stage = "", training_epoch = None, learning_rate = None):
  log_text = "  {}".format(metrics) if metrics else ""
  if training_epoch is not None:
      log_text = "Epoch: {}".format(training_epoch) + log_text
  if learning_rate and learning_rate > 0.0:
      log_text += "  Learning rate: {:.2E}".format(learning_rate)
  log_text = "Results - " + log_text
  if stage:
      log_text = "{} ".format(stage) + log_text
  print(log_text, flush=True)

def run_evaluation_for_training(trainer, evaluator, val_loader):
    evaluator.run(val_loader)
    log_metrics(evaluator.state.metrics, "Evaluation", trainer.state.epoch)




def get_trainer_and_evaluator(
    model,
    device, 
    metrics = None,
    criterion = None,
    optimizer = None,
    lr_scheduler = None,
    save_checkpoint_dir = None, 
    val_loader = None,

  ) :
  assert criterion is not None, "Criterion must be provided"
  assert optimizer is not None, "Optimizer must be provided"
  assert metrics is not None, "Metrics must be provided"

  trainer = create_supervised_trainer(
    model, 
    optimizer, 
    criterion, 
    device=device, 
    output_transform=custom_output_transform
  )

  for name, metric in metrics.items() :
    metric.attach(trainer, name)

  if lr_scheduler :
    trainer.add_event_handler(Events.EPOCH_COMPLETED, lambda engine : lr_scheduler.step())
  

  evaluator = create_supervised_evaluator(model = model, metrics = metrics, device = device)

  if save_checkpoint_dir: # when complete an epoches, checkpoint will automatic save
      to_save = {"model": model, "optimizer": optimizer}
      if lr_scheduler:
          to_save["lr_scheduler"] = lr_scheduler
      checkpoint = Checkpoint(
          to_save,
          save_checkpoint_dir,
          n_saved=1,
          global_step_transform=global_step_from_engine(trainer),
      )
      trainer.add_event_handler(Events.EPOCH_COMPLETED, checkpoint)

  trainer.add_event_handler(Events.EPOCH_COMPLETED, log_training_results, optimizer)

  trainer.add_event_handler(
        Events.EPOCH_COMPLETED, run_evaluation_for_training, evaluator, val_loader
    )

  return trainer, evaluator


def train_model(
      model, 
      trainLoader, 
      valLoader, 
      device, 
      learning_rate = 1e-1,
      num_epochs = 50, 
      criterion = None, 
      optimizer = None, 
      metrics = None,
      lr_scheduler = None, 
      save_checkpoint_dir = None, 
      config = None, 
    ) :

  model.to(device)

  trainer, evaluator = get_trainer_and_evaluator(
     model = model,
     device = device,
     metrics = metrics,
     criterion = criterion,
     optimizer = optimizer,
     lr_scheduler = lr_scheduler,
     val_loader = valLoader,
     save_checkpoint_dir=save_checkpoint_dir,
  )

  ### Log to wandb
  wandb.init(
      project="mobilenetv2_quantized",   # tên project
      name="qat_run",                    # optional: đặt tên run
      config=config                      # log config
  )
  
  wandb_logger = WandBLogger()  
  
  wandb_logger.attach(
      trainer,
      log_handler=OutputHandler(
          tag="train",
          metric_names=["loss", "accuracy"],   # metric đã được evaluator/train engine tính
          global_step_transform=lambda e, _: e.state.epoch  # step = epoch
      ),
      event_name=Events.EPOCH_COMPLETED,
  )

  # Validation metrics (theo epoch)
  
  # wandb_logger.attach(
  #     evaluator,
  #     log_handler=OutputHandler(
  #         tag="val",
  #         metric_names=["loss", "accuracy"],
  #         global_step_transform=lambda e, _: e.state.epoch  # step = epoch
  #     ),
  #     event_name=Events.EPOCH_COMPLETED,
  # )



  print("Running evaluation before training")
  evaluator.run(valLoader)
  log_metrics(evaluator.state.metrics, "Evaluation", trainer.state.epoch)

  ### run BN re-estimation
  if config.reestimate_bn_stats:
      evaluator.add_event_handler(
          Events.EPOCH_STARTED, ReestimateBNStats(model, trainLoader)
      )
  ### train
  print("\t Starting Training")
  trainer.run(trainLoader, max_epochs = num_epochs)
  print("\t Finished Training")

  return model

def evaluate_model(
      model, 
      trainLoader, 
      valLoader, 
      device, 
      learning_rate = 1e-1,
      num_epochs = 50, 
      criterion = None, 
      optimizer = None, 
      metrics = None,
      lr_scheduler = None, 
      save_checkpoint_dir = None, 
      config = None, 
  ):
  model.to(device)
  trainer, evaluator = get_trainer_and_evaluator(
     model = model,
     device = device,
     metrics = metrics,
     criterion = criterion,
     optimizer = optimizer,
     lr_scheduler = lr_scheduler,
     val_loader = valLoader,
     save_checkpoint_dir=save_checkpoint_dir,
  )

  print("Start Evaluating")
  evaluator.run(valLoader)
  final_metrics = evaluator.state.metrics
  print(final_metrics)
