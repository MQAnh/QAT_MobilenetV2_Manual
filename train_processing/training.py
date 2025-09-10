import torch
from torch import nn, optim
from ignite.engine import Events, create_supervised_trainer, create_supervised_evaluator
from ignite.handlers import Checkpoint, global_step_from_engine
from utils.qat_utils import ReestimateBNStats
from utils.wandb_log_config import configure_wandb_logging
import copy



def custom_output_transform(x, y, y_pred, loss) :
   return y_pred, y

def log_weights_oscillations(model): 
  conv = copy.deepcopy(model.features[0][0])
  conv.fix_ranges()
  
  # #debug
  # print(f"weight before quantize : {conv.weight[0][0][0]}")
  # print(f"max weight : {torch.max(conv.weight)}, min weight : {torch.min(conv.weight)}")
  # print(f"min quantizer: {conv.weight_quantizer.quantizer.x_min}")
  # print(f"max quantizer : {conv.weight_quantizer.quantizer.x_max}")
  # print(f"scale quantizer: {conv.weight_quantizer.quantizer.scale}")
  # print(f"zero point quantizer : {conv.weight_quantizer.quantizer.zero_point}")

  # print(f"weight after quantize : {conv.quantize_weights(conv.weight[0][0][0])}")
  # exit(0)
  
  return conv.quantize_weights(conv.weight[0][0][0][0])


def log_training_results(trainer, optimizer, model): 
   learning_rate = optimizer.param_groups[0]["lr"]
   log_weights = log_weights_oscillations(model)
   log_metrics(trainer.state.metrics, "Training", trainer.state.epoch, learning_rate, log_weights)

def log_metrics(metrics, stage = "", training_epoch = None, learning_rate = None, log_weights = None):
  log_text = "  {}".format(metrics) if metrics else ""
  if (log_weights is not None) : log_text = f" weight : {log_weights}" + log_text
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

  @trainer.on(Events.ITERATION_COMPLETED)
  def attach_model(engine):
      engine.state.model = model

  for name, metric in metrics.items() :
    metric.attach(trainer, name)

  if lr_scheduler :
    trainer.add_event_handler(Events.EPOCH_COMPLETED, lambda engine : lr_scheduler.step())
  

  evaluator = create_supervised_evaluator(model = model, metrics = metrics, device = device)

  # if save_checkpoint_dir: # when complete an epoches, checkpoint will automatic save
  #     to_save = {"model": model, "optimizer": optimizer}
  #     if lr_scheduler:
  #         to_save["lr_scheduler"] = lr_scheduler
  #     checkpoint = Checkpoint(
  #         to_save,
  #         save_checkpoint_dir,
  #         n_saved=1,
  #         global_step_transform=global_step_from_engine(trainer),
  #     )
  #     trainer.add_event_handler(Events.EPOCH_COMPLETED, checkpoint)

  trainer.add_event_handler(Events.EPOCH_COMPLETED, log_training_results, optimizer, model)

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
  wandb_logger = configure_wandb_logging(
     trainer = trainer,
     evaluator= evaluator,
     model = model,
     name_project=config.wandb_name_project,
     name_experiment=config.wandb_name_experiment,
     config=config,
  )

  # # #debug
  # i = 0
  # for images, labels in trainLoader : 
  #   ReestimateBNStats(model, trainLoader)
  #   model.train()
  #   images = images.to("cuda")
  #   labels = labels.to("cuda")
  #   outputs = model(images)
  #   loss = criterion(outputs, labels)
  #   optimizer.zero_grad()
  #   loss.backward()
  #   optimizer.step()

  #   i += 1 
  #   conv = model.features[0][0]
  #   print(f"i_th : {i}")

  #   # print("grad mean:", conv.weight.grad.mean().item(), "grad std:", conv.weight.grad.std().item())
  #   print(f"max weight : {torch.max(conv.weight)}, min weight : {torch.min(conv.weight)}")
  #   print(f"scale, zero_point  : {conv.weight_quantizer.quantizer.scale, conv.weight_quantizer.quantizer.zero_point}")
  #   print(f"weight before quantize : {conv.weight[0][0][0]}")
  #   print(f"weight after quantize : {conv.quantize_weights(conv.weight[0][0][0])}")

  # conv = model.features[0][0]
  # print(conv.weight[0][0][0])
  # print(f"max weight : {torch.max(conv.weight)}, min weight : {torch.min(conv.weight)}")

  # print(f"weight before quantize : {conv.weight[0][0][0]}")
  # print(f"max weight : {torch.max(conv.weight)}, min weight : {torch.min(conv.weight)}")
  # print(f"min quantizer: {conv.weight_quantizer.quantizer.x_min}")
  # print(f"max quantizer : {conv.weight_quantizer.quantizer.x_max}")
  # print(f"scale quantizer: {conv.weight_quantizer.quantizer.scale}")
  # print(f"zero point quantizer : {conv.weight_quantizer.quantizer.zero_point}")

  # print(f"weight after quantize : {conv.quantize_weights(conv.weight[0][0][0])}")

  # exit(0)


  print("Running evaluation before training")
  evaluator.run(valLoader)
  log_metrics(evaluator.state.metrics, "Evaluation", trainer.state.epoch)

  ## run BN re-estimation
  if config.reestimate_bn_stats:
      trainer.add_event_handler(
          Events.EPOCH_STARTED, ReestimateBNStats(model, trainLoader)
      )

  # ### debug
  # @trainer.on(Events.ITERATION_COMPLETED)
  # def debugmodel(engine, model = model, trainLoader = trainLoader, max_epochs = num_epochs):
  #   print(f"i_th : {engine.state.iteration}, epoch : {engine.state.epoch}")
  #   conv = model.features[0][0]
  #   print(conv.weight[0][0][0])
  #   print(f"max weight : {torch.max(conv.weight)}, min weight : {torch.min(conv.weight)}")
  #   print(f"scale, zero_point  : {conv.weight_quantizer.quantizer.scale, conv.weight_quantizer.quantizer.zero_point}")
  #   if (engine.state.epoch == 2) : exit(0)

  ### train
  print("\t Starting Training")
  trainer.run(trainLoader, max_epochs = num_epochs)
  print("\t Finished Training")

  return model

