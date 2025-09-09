import torch

def get_optimzer_and_lr_scheduler(
    model,
    params,
    learning_rate = 1e-1,
    momentum = 0.9,
    weight_decay = 1e4-4,
    learning_rate_scheduler = None
):
    """
    Get the optimizer and learning rate scheduler for the model.
    ------------
    parameters : 
        model : The model to optimize.
        params : The parameters to optimize.
        learning_rate : The learning rate for the optimizer.
        momentum : The momentum for the optimizer.
        weight_decay : The weight decay for the optimizer.
        learning_rate_scheduler : The learning rate scheduler for the lr_scheduler.
    ------------
    Output : 
        optimizer : The optimizer for the model. (default: SGD)
        lr_scheduler : The learning rate scheduler for the optimizer.
    """

    optimizer = torch.optim.SGD(
        params,     
        learning_rate,
        momentum=momentum,
        weight_decay=weight_decay
    )

    scheduler = None

    if learning_rate_scheduler is not None:
        milestones = [int(p) for p in learning_rate_scheduler.split(':')[1:]]
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.1)

    return optimizer, scheduler
